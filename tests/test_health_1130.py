"""2026-11-30 health review: monitor F-72 / R-78, F-74 / R-80, F-73 / R-79."""
from datetime import datetime, timedelta, timezone

from desk import analyst as A
from desk.config import load_config
from desk.monitor import baseline_view, docs_only, stale_checkout_alarms

REAL_BRIEF = ("Sixteen positions held against a limit of twenty-five; regime risk-on; drawdown 3.0% from the "
              "high-water mark. Concern on CROX (no trade) for insider selling; nothing exits within seven days.")


def test_a_placeholder_or_stub_brief_is_unusable():
    assert A.brief_unusable("placeholder")                      # 2026-11-27, verbatim
    assert A.brief_unusable("")
    assert A.brief_unusable("Placeholder text for the brief goes here once written by the analyst today ok.")
    assert A.brief_unusable("All fine today.")
    assert not A.brief_unusable(REAL_BRIEF)


def test_review_flags_the_brief_but_keeps_the_verdicts(monkeypatch):
    reply = {"data_concerns": [], "brief": "placeholder",
             "verdicts": [{"symbol": "CROX", "action": "REDUCE", "reason": "insider selling", "confidence": 0.6}]}
    seen = {}
    monkeypatch.setattr(A, "_call_json", lambda *a, **k: dict(reply))
    monkeypatch.setattr(A.telemetry, "agent_output", lambda role, *a, **k: seen.update(k))
    out = A.review({"holdings": [{"symbol": "CROX"}], "candidates": [], "regime": {"label": "risk-on"}},
                   {"analyst": {"model": "m", "max_web_searches": 0}})
    assert out["brief_unusable"] and out["verdicts"][0]["action"] == "REDUCE"
    assert seen["brief_unusable"] is True


def test_the_desk_brief_says_so_instead_of_printing_it():
    run = open("run_daily.py").read()
    i, j = run.index('get("brief_unusable")'), run.index('brief += "\\n\\nANALYST\\n" + plan["analyst_out"]["brief"]')
    assert i < j and "UNUSABLE_BRIEF" in run[i:j]
    assert '"brief_unusable"' in open("desk/monitor.py").read()   # the monitor counts it with the other contracts


RUN = {"event": "run_start", "job": "desk", "branch": "main", "behind_main": 2, "ts": "2026-11-30T21:40:02+00:00",
       "run_id": "f6dc990e162e", "code": "0ae710a"}


def test_docs_only_paths():
    assert docs_only(["README.md"]) and docs_only(["docs/plan.txt", "notes/x.md"])
    assert not docs_only(["README.md", "desk/monitor.py"]) and not docs_only(["config.yaml"])
    assert not docs_only([]) and not docs_only(None)


def test_a_docs_only_lag_is_a_note_not_an_alarm():
    notes = []
    ev = [dict(RUN, missing_commits=["d21020f README: refresh the backtest trials table"], missing_paths=["README.md"])]
    assert stale_checkout_alarms(ev, notes) == []
    assert len(notes) == 1 and notes[0]["severity"] == "SEV4" and "README.md" in notes[0]["detail"]
    assert "parity replay assumes" not in notes[0]["detail"]
    assert stale_checkout_alarms(ev) == []                          # no notes list given: still no alarm


def test_a_code_lag_or_an_unknown_one_still_alarms():
    code = [dict(RUN, missing_paths=["README.md", "desk/analyst.py"])]
    a = stale_checkout_alarms(code, [])
    assert a[0]["severity"] == "SEV2" and "parity replay assumes" in a[0]["detail"]
    assert stale_checkout_alarms([RUN])[0]["severity"] == "SEV2"   # paths not recorded: not assumed harmless
    off = [dict(RUN, branch="health-1130", missing_paths=["README.md"])]
    assert stale_checkout_alarms(off, [])[0]["severity"] == "SEV1"  # off main is the wrong code whatever it lacks


def _ev(day, job="desk"):
    return {"event": "run_start", "job": job, "ts": f"{day}T21:40:00+00:00"}


def test_a_thin_baseline_reaches_back_until_it_has_enough_runs():
    start = datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc)
    days = [(start - timedelta(days=n)).date().isoformat() for n in range(1, 29)]
    events = [_ev(d) for d in days]
    incidents = set(days[:9])                                       # the last 9 days were all incident days
    b = baseline_view(events, incidents, start=start, days=7, max_days=28, min_runs=10)
    assert b["days"] == 21 and b["runs"] == 11          # 14 days kept 4: n=10..20 (day 21 is just before the cut)
    assert baseline_view(events, incidents, start=start, days=7, max_days=28, min_runs=0)["runs"] == 0
    assert baseline_view(events, set(days), start=start, days=7, max_days=28, min_runs=10)["days"] == 28
    assert baseline_view(events, incidents)["runs"] == 19            # old call: every event given, no window


def test_config_sets_the_fallback():
    m = load_config()["monitor"]
    assert m["baseline_max_days"] >= m["baseline_days"] and m["baseline_min_runs"] > 0
