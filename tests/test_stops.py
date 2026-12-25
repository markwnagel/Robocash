"""The morning stop check (desk/stops.py, check_stops.py) and the alarm for a stop the broker rejected after accepting it
(GKOS 2026-11-09, MSI 2026-12-17)."""
import sys
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

import check_stops
import run_daily
from desk import monitor as M
from desk import stops
from desk import trials as T
from desk.execution import Broker

TODAY = date(2026, 12, 17)


class FakeBroker:
    def __init__(self, price=110.0, stop=None, rejected=None, close=None, error=False, rests=True, refuses=False):
        self.price, self.stop, self.rejected, self.close_, self.error = price, stop, rejected, close, error
        self.rests, self.refuses, self.placed = rests, refuses, []

    def positions(self):
        return {"MSI": {"qty": 12.0, "current_price": self.price}}

    def live_exit_orders(self, sym):
        return {"stop": self.stop, "target": None, "close": self.close_, "error": self.error, "rejected": self.rejected}

    def submit_exit_protection(self, sym, qty, stop, target):
        if self.refuses:
            raise RuntimeError("rejected")
        self.placed.append((sym, qty, stop, target))
        self.stop = object() if self.rests else None


def _st(**kw):
    return {"positions": {"MSI": {"qty": 12, "stop": 100.0, "filled": True, **kw}}}


def _rejected():
    return SimpleNamespace(id="o1", created_at=datetime(2026, 12, 16, 21, 43, tzinfo=timezone.utc))


def _check(b, st=None, **kw):
    return stops.check(st or _st(), b, settle=0, **kw)


def test_a_rejected_stop_is_put_back_at_the_level_on_record():
    b = FakeBroker(rejected=_rejected())
    r = _check(b)
    assert b.placed == [("MSI", 12, 100.0, None)]
    assert r["restored"] == r["rejected"] == ["MSI"] and not r["unprotected"]
    assert stops.REJECTED in r["notes"][0] and "2026-12-16" in r["notes"][0]


@pytest.mark.parametrize("kw", [{"stop": object()}, {"close": object()}])
def test_a_resting_stop_or_a_working_sale_is_left_alone(kw):
    b = FakeBroker(**kw)
    r = _check(b)
    assert not b.placed and not r["notes"] and r["checked"] == 1


def test_a_price_through_the_stop_alerts_and_never_orders():
    b = FakeBroker(price=99.0)
    r = _check(b)
    assert not b.placed and r["unprotected"] == ["MSI"] and "99.00" in r["notes"][0]


@pytest.mark.parametrize("kw,kind", [({"error": True}, "unverified"), ({"refuses": True}, "unprotected"),
                                     ({"rests": False}, "unprotected")])
def test_a_stop_that_cannot_be_confirmed_is_never_called_restored(kw, kind):
    r = _check(FakeBroker(**kw))
    assert r[kind] == ["MSI"] and not r["restored"]


def test_a_holding_with_no_level_on_record_is_left_to_the_desk():
    b = FakeBroker()
    assert _check(b, {"positions": {}})["checked"] == 0 and _check(b, _st(stop=None))["checked"] == 0 and not b.placed


def test_an_unresolved_problem_is_news_once_a_day(tmp_path, monkeypatch):
    monkeypatch.setattr(stops, "CHECK_FILE", tmp_path / "c.json")
    assert len(stops.save(TODAY, _check(FakeBroker(price=99.0)))) == 1
    assert stops.save(TODAY, _check(FakeBroker(price=98.5))) == []          # the same problem at a new price
    assert stops.load(TODAY)["runs"] == 2
    assert stops.brief_lines(TODAY, True)[0].startswith("morning stop check: MSI")
    assert "did not run today" in stops.brief_lines(date(2026, 12, 18), True)[0]
    assert stops.brief_lines(date(2026, 12, 18), False) == []              # not installed: nothing to say


@pytest.mark.parametrize("open_,argv,placed,mails", [(True, [], 1, 1), (True, ["--dry-run"], 1, 0), (False, [], 0, 0)])
def test_the_job_acts_only_in_the_session_and_a_dry_run_keeps_quiet(open_, argv, placed, mails, tmp_path, monkeypatch):
    b, sent = FakeBroker(rejected=_rejected()), []
    b.is_trading_day, b.market_open, b.account = lambda d: True, lambda: open_, lambda: {"account_number": "A1"}
    monkeypatch.setattr(stops, "CHECK_FILE", tmp_path / "c.json")
    monkeypatch.setattr(stops.time, "sleep", lambda s: None)
    monkeypatch.setattr(check_stops, "Broker", lambda *a, **k: b)
    monkeypatch.setattr(check_stops, "TradingClient", lambda *a, **k: None)
    monkeypatch.setattr(check_stops, "alpaca_keys", lambda: ("k", "s"))
    monkeypatch.setattr(check_stops, "load_state", lambda: {**_st(), "account_number": "A1"})
    monkeypatch.setattr(check_stops, "send_email", lambda *a, **k: sent.append(a) or "emailed")
    monkeypatch.setattr(sys, "argv", ["check_stops.py", *argv])
    check_stops.main()
    assert len(b.placed) == placed and len(sent) == mails                  # Broker's own dry_run stops the real order
    assert stops.CHECK_FILE.exists() == bool(mails)


def _order(status, stop=100.0):
    from alpaca.trading.enums import OrderSide
    return SimpleNamespace(symbol="MSI", side=OrderSide.SELL, stop_price=stop, limit_price=None, id=status,
                           status=SimpleNamespace(value=status))


@pytest.mark.parametrize("statuses,rejected", [(["rejected", "expired"], True), (["new", "rejected"], False),
                                               (["expired"], False), ([], False)])
def test_only_the_latest_stop_counts_as_rejected(statuses, rejected):
    legs = Broker(SimpleNamespace(get_orders=lambda req: [_order(s) for s in statuses])).live_exit_orders("MSI")
    assert (legs["rejected"] is not None) == rejected


def test_the_desk_says_a_rejected_stop_left_the_holding_bare(monkeypatch):
    monkeypatch.setattr(run_daily.telemetry, "order_event", lambda *a, **k: None)
    notes = []
    run_daily.ensure_stop(FakeBroker(rejected=_rejected()), "MSI", _st()["positions"]["MSI"], notes)
    assert "protective stop re-placed at 100.00" in notes[0] and stops.REJECTED in notes[0]
    notes = []
    run_daily.ensure_stop(FakeBroker(), "MSI", _st()["positions"]["MSI"], notes)   # day-one legs expire: routine
    assert notes == ["MSI protective stop re-placed at 100.00 (GTC)"]


def _ev(job, **kw):
    return [{"event": "run_start", "job": job, "run_id": "r", "ts": "2026-12-17T13:40:00-08:00", "trigger": "launchd"},
            {"event": "run_end", "job": job, "run_id": "r", "ts": "2026-12-17T13:45:00-08:00", "status": "ok", **kw}]


@pytest.mark.parametrize("job,fields,want", [
    ("desk", {"stops_rejected": 1}, {"stop-rejected-desk-2026-12-17": "SEV1"}),
    ("stops", {"stops_rejected": 1}, {"stop-rejected-stops-2026-12-17": "SEV2"}),      # found early, put back
    ("stops", {"unprotected": 1}, {"stops-unprotected-2026-12-17": "SEV1"}),
    ("stops", {"unprotected": 0, "stops_rejected": 0}, {})])
def test_a_lost_stop_raises_an_alarm(job, fields, want):
    assert {a["key"]: a["severity"] for a in M.hard_alarms({}, {}, None, _ev(job, **fields))} == want


def test_one_and_many_are_the_same_note():
    brief = lambda n: f"Notes:\n  - {n}\n"  # noqa: E731
    rows = M.brief_signatures({"2026-12-18": brief("1 open slot left unfilled")},
                              {"2026-12-17": brief("3 open slots left unfilled")})
    assert [r["new"] for r in rows] == [False]


def test_an_unused_regime_band_does_not_change_the_strategy_id(live_cfg):
    without = {**live_cfg, "regime": {k: v for k, v in live_cfg["regime"].items() if k != "off_band_pct"}}
    wide = {**live_cfg, "regime": {**live_cfg["regime"], "off_band_pct": 0.02}}
    assert T.current_config_id(live_cfg) == T.current_config_id(without) != T.current_config_id(wide)


def _trial(cid, sr, day, ov, tag=""):
    return {"config_id": cid, "start": "2023-09-11", "end": "2026-09-11", "universe_id": "pit", "overrides": ov,
            "ts": f"{day}T00:00:00+00:00", "tag": tag, "total": sr * 10, "maxdd": -0.2, "sharpe_annual": sr * 16,
            "stats": {"sr_daily": sr, "n_obs": 750, "skew": 0.0, "kurt": 3.0}}


def test_the_current_trial_is_the_running_config_not_the_last_release(live_cfg):
    log = [_trial("v20", 0.05, "2026-10-18", {}),
           _trial("a", 0.07, "2026-12-08", {"regime.off_band_pct": 0.0}, "band"),
           _trial("band", 0.09, "2026-12-08", {"regime.off_band_pct": 0.02}, "band"),
           _trial("b", 0.07, "2026-12-19", {"regime.risk_off_scale": 0.5}, "scale")]
    s = T.summary(log, 0, live_cfg)
    assert s["current"]["total"] == pytest.approx(0.7) and s["current"]["runs"] == 2
    assert [r["label"] for r in s["rows"]] == ["regime.off-band-pct 0.02", "config.yaml",
                                               "config.yaml as of 2026-10-18 (superseded)"]


def test_the_audit_does_not_put_forward_a_variant_already_studied(live_cfg, tmp_path, monkeypatch):
    import audit
    p = tmp_path / "state" / "history" / "trials.jsonl"
    T.record(p, {})
    p.write_text("")
    for t in (_trial("a", 0.07, "2026-12-08", {"regime.off_band_pct": 0.0}, "band"),
              _trial("band", 0.09, "2026-12-08", {"regime.off_band_pct": 0.02}, "band")):
        T.record(p, t)
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    text = audit.trials_section(live_cfg)
    assert "already studied 2026-12-08 (band)" in text and "candidate" not in text


def test_a_clean_morning_is_reported_not_silent(tmp_path, monkeypatch):
    monkeypatch.setattr(stops, "CHECK_FILE", tmp_path / "c.json")
    stops.save(TODAY, _check(FakeBroker(stop=object())))
    stops.save(TODAY, _check(FakeBroker(stop=object())))
    assert stops.brief_lines(TODAY, True) == ["morning stop check: 2 runs, 1 holding(s), every stop in place"]


def test_the_health_report_lists_jobs_without_a_slot_check():
    payload = {"run": {"window_start": "a", "window_end": "b"}, "runs": {"desk": {"matched": [1], "missed": []}},
               "jobs": {"desk": {"status": {"ok": 1}}, "monitor": {"ended": 1},
                        "stops": {"ended": 4, "status": {"ok": 4}, "orphaned": [],
                                  "runs": [{"checked": 10, "restored": 0, "unprotected": 0}]}},
               "signals": {}, "coverage": {}, "hard_alarms": []}
    text = M.fallback_report(payload, "", scheduled=True)
    assert "- **stops**: 4 run(s); statuses {'ok': 4}; orphaned 0; latest checked 10, restored 0, unprotected 0" in text
    assert "**monitor**" not in text


def test_new_job_scripts_show_in_the_change_list(tmp_path):
    from desk.report import diff_fingerprint, fingerprint
    (tmp_path / "config.yaml").write_text("a: 1\n")
    (tmp_path / "launchd").mkdir()
    before = fingerprint(tmp_path)
    (tmp_path / "check_stops.py").write_text("x")
    (tmp_path / "launchd" / "teamrobo-stops").write_text("y")
    changes = " ".join(diff_fingerprint(before, fingerprint(tmp_path)))
    assert "check_stops.py" in changes and "launchd/teamrobo-stops" in changes


class _Zeros(dict):
    """Attribution fields this test does not exercise read as nothing."""
    def __missing__(self, key):
        return 0


def test_a_sliver_on_one_side_is_shown_in_dollars():
    from desk import parity
    pair = lambda lq, bu: {"symbol": "LTH", "live": {"px": 47.84, "qty": lq, "pnl": -220.0, "day": "d", "exit": "", "exit_date": ""},  # noqa: E731
                           "bt": {"usd": bu, "px": 45.8, "pnl": -1.0, "day": "d", "exit": "", "exit_date": ""}}
    res = {"window": "w", "live_return": 0, "backtest_return": 0, "equity_gap_pts": 0, "spy_return": 0,
           "live_cash_share": 0.17, "backtest_cash_share": 0.27, "live_cash_now": 0.43, "backtest_entries": 1,
           "entries": _Zeros({"both": 1, "backtest_only": 0, "live_only": 0, "overlap": 1}),
           "attribution_pts": _Zeros({"matched_difference": -0.2, "matched_live": 0, "matched_backtest": 0, "backtest_only_gated": 0,
                               "backtest_only_other": 0, "live_only": 0, "residual": 0,
                               "matched_pairs": 1, "matched_size": 0, "matched_return": 0,
                               "matched_worst": parity.split_pairs([pair(126, 183.0)], 100000)["matched_worst"]})}
    md = "\n".join(parity.markdown(res))
    assert "size $6,028 live vs $183 backtest" in md and "3292%" not in md and "(live today 43%)" in md


def test_a_skipped_last_run_keeps_the_stop_counts():
    """2026-12-24: the 10:40 slot found the half-day session closed, and the report dropped the counts."""
    payload = {"run": {"window_start": "a", "window_end": "b"}, "runs": {},
               "jobs": {"stops": {"ended": 4, "status": {"ok": 3, "skipped": 1}, "orphaned": [],
                                  "runs": [{"checked": 10, "restored": 1, "unprotected": 0}, {"status": "skipped"}]}},
               "signals": {}, "coverage": {}, "hard_alarms": []}
    text = M.fallback_report(payload, "", scheduled=True)
    assert "latest checked 10, restored 1, unprotected 0" in text
