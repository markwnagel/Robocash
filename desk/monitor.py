"""Deterministic half of the agent reliability monitor: expected runs, golden signals per agent, baselines,
error signatures, hard alarms, and a fallback report. No network and no LLM here - monitor.py gathers the
inputs, calls Claude with agent-monitor-prompt.md, and stores the result.

The arithmetic lives in code on purpose: the model interprets numbers, it does not compute them.
"""
from __future__ import annotations

import math
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta

import yaml

from .telemetry import API_ACCESS as telemetry_API_ACCESS, is_production, signature

from .schedule import expected_runs, match_runs, schedule_slots  # noqa: F401  (shared with the jobs)


def _ts(e: dict) -> datetime:
    return datetime.fromisoformat(e["ts"])


def pct(xs: list, q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def robust(xs: list) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    med = statistics.median(xs)
    return {"n": len(xs), "median": round(med, 4), "p95": round(pct(xs, 0.95), 4),
            "mad": round(statistics.median([abs(x - med) for x in xs]), 4)}


def delta(window: dict, base: dict) -> dict:
    """Relative change and robust z of the window median against the baseline, per the prompt's thresholds."""
    if not window.get("n") or not base.get("n") or base.get("median") in (None, 0):
        return {}
    rel = (window["median"] - base["median"]) / abs(base["median"])
    sd = 1.4826 * base.get("mad", 0)
    return {"rel_change": round(rel, 3), "robust_z": round((window["median"] - base["median"]) / sd, 2) if sd else None}


def commits_since(root, since) -> list:
    """[{sha, date, subject}] committed to the checkout since `since`, newest first; [] outside git. The report
    said "not a git repository - no commit history" every day, so each code change could only be read as
    "file X edited" with no reason attached (2026-10-02)."""
    try:
        out = subprocess.run(["git", "-C", str(root), "log", f"--since={since.isoformat()}", "-n", "30",
                              "--format=%h%x09%cI%x09%s"], capture_output=True, text=True, timeout=10)
    except Exception:
        return []
    if out.returncode != 0:
        return []
    rows = [ln.split("\t", 2) for ln in out.stdout.splitlines() if ln.count("\t") >= 2]
    return [{"sha": a, "date": d, "subject": subj} for a, d, subj in rows]


def feed_signals(events: list) -> dict:
    """Per data feed: how many items were kept and how many dropped as unrelated, and which symbols lost the
    most. The headline filter's effect as numbers, where the monitor had only the brief's wording (R-38)."""
    out = {}
    for e in events:
        if e.get("event") != "feed_quality":
            continue
        f = out.setdefault(e.get("feed", "?"), {"symbols": 0, "kept": 0, "dropped_unrelated": 0, "_by": {}})
        if "unrelated" in e:
            # news_classified (desk/facts.py): `shown` headlines read by the classifier, `unrelated` of them not
            # about the company - the keyword filter's leak. Summed as 0/0 under the news feed's names (F-59).
            dropped = int(e.get("unrelated") or 0)
            kept = max(0, int(e.get("shown") or 0) - dropped)
        else:
            kept, dropped = int(e.get("kept") or 0), int(e.get("dropped_unrelated") or 0)
        f["symbols"] += 1
        f["kept"] += kept
        f["dropped_unrelated"] += dropped
        f["_by"][e.get("symbol")] = f["_by"].get(e.get("symbol"), 0) + dropped
    for f in out.values():
        by = f.pop("_by")
        f["most_dropped"] = [[s, n] for s, n in sorted(by.items(), key=lambda x: -x[1])[:5] if n]
    return out


def role_signals(events: list) -> dict:
    """Golden signals per LLM role: rate, errors, duration, tokens and cost, plus output-contract checks."""
    calls, outputs = defaultdict(list), defaultdict(list)
    for e in events:
        if e.get("event") == "llm_call":
            calls[e["role"]].append(e)
        elif e.get("event") == "agent_output":
            outputs[e["role"]].append(e)
    out = {}
    for role in sorted(set(calls) | set(outputs)):
        c, o = calls.get(role, []), outputs.get(role, [])
        outcomes = Counter(x.get("outcome") for x in c)
        costs = [x.get("cost_usd") for x in c]
        req = sum(x.get("requested") or 0 for x in o)
        ret = sum(x.get("returned") or 0 for x in o if x.get("returned") is not None)
        out[role] = {
            "calls": len(c), "outcomes": dict(outcomes),
            # Which model answered and at what price - recorded on every call (served_by since R-19, price_per_mtok
            # since 2026-10-21) but not passed on, so the classifier's move to Sonnet read twice as an unexplained
            # cost drop (F-44, 10-20 and 10-22).
            "models": dict(Counter(x.get("served_by") or x.get("model") for x in c)),
            "price_per_mtok": sorted({tuple(x["price_per_mtok"]) for x in c if x.get("price_per_mtok")}),
            "error_rate": round(1 - outcomes.get("ok", 0) / len(c), 3) if c else None,
            "fallback_served": sum(1 for x in c if x.get("fallback")),
            "stop_reasons": dict(Counter(x.get("stop_reason") for x in c)),
            "latency_s": robust([x.get("latency_s") for x in c]),
            "input_tokens": robust([x.get("input_tokens") for x in c]),
            "output_tokens": robust([x.get("output_tokens") for x in c]),
            "cost_usd": robust(costs), "cost_total_usd": round(sum(x for x in costs if x), 4),
            "cost_unknown_calls": sum(1 for x in costs if x is None),
            "web_searches": sum(x.get("web_searches") or 0 for x in c),
            "web_search_usd_total": round(sum(x.get("web_search_usd") or 0 for x in c), 4),
            # What went in, so token growth can be split into a bigger prompt, more symbols, or search results.
            # Recorded on every call since R-19 but not passed on: on 10-02 the red team's "doubling" was read
            # as unexplained when its prompt was flat at ~26.5k chars for 12 symbols and the tokens tracked the
            # number of searches (43.5k with 1, 108.8k with 2) - F-19.
            "input_chars": robust([x.get("input_chars") for x in c]),
            "prompt_symbols": robust([x.get("prompt_symbols") for x in c]),
            "input_tokens_by_web_searches": {
                str(k): robust([x.get("input_tokens") for x in c if (x.get("web_searches") or 0) == k])
                for k in sorted({x.get("web_searches") or 0 for x in c})},
            "calls_detail": [{k: x.get(k) for k in ("ts", "started_at", "run_id", "served_by", "price_per_mtok",
                                                    "input_tokens", "output_tokens", "web_searches",
                                                    "web_fetches", "server_blocks", "server_result_chars",
                                                    "prompt_symbols", "input_chars", "prompt_fact_chars",
                                                    "prompt_fact_fields", "prompt_fact_field_symbols", "latency_s")}
                             for x in c[-10:]],
            "max_turns": max((x.get("turns") or 0 for x in c), default=0),
            "outputs": len(o), "no_answer": sum(1 for x in o if x.get("returned") is None),
            "skipped": dict(Counter(x["skipped"] for x in o if x.get("skipped"))),
            "coverage": round(ret / req, 3) if req else None,
            # Every counter a role reports about its own output. web_only_capped was emitted from 2026-10-09 but not
            # listed here, so the monitor could not see the fix it was verifying (R-38); brief_regime_mismatch (F-37)
            # was missing the same way until 2026-10-20.
            "contract": {k: sum(x.get(k) or 0 for x in o)
                         for k in ("brief_over_limit", "brief_regime_mismatch", "brief_no_trade_mismatch", "brief_unusable",
                                   "brief_field_names", "severity_out_of_range", "fell_back", "trimmed_for_length",
                                   "high_severity", "crowded_unsupported", "web_only_capped", "web_undated_capped", "web_citations",
                                   "web_citations_dated", "web_searched_uncited", "flagged", "empty_reply")
                         if any(k in x for x in o)},
            "web_citation_max_age_days": max((x["web_citation_max_age_days"] for x in o
                                              if x.get("web_citation_max_age_days") is not None), default=None),
            "unrequested_examples": sorted({s for x in o for s in (x.get("unrequested") or [])})[:10],
            "missing_examples": sorted({s for x in o for s in (x.get("missing") or [])})[:10],
            "errors": [x.get("error") for x in c if x.get("error")][:3],
        }
    return out


def job_signals(events: list, now: datetime, orphan_after: timedelta = timedelta(hours=2)) -> dict:
    starts = {e["run_id"]: e for e in events if e.get("event") == "run_start"}
    ends = {e["run_id"]: e for e in events if e.get("event") == "run_end"}
    jobs = defaultdict(lambda: {"started": 0, "ended": 0, "status": Counter(), "durations": [], "orphaned": [],
                                "in_progress": [], "errors": [], "fields": [], "kinds": Counter()})
    for rid, s in starts.items():
        j = jobs[s["job"]]
        j["started"] += 1
        end = ends.get(rid)
        prod = is_production(s, end)
        j["kinds"]["scheduled" if prod else "manual_or_test"] += 1
        if end is None:
            (j["orphaned"] if now - _ts(s) > orphan_after else j["in_progress"]).append(
                {"run_id": rid, "started": s["ts"]})
            continue
        j["ended"] += 1
        j["status"][end.get("status")] += 1
        if prod:                  # a dry run's 1-second duration is not the job's latency
            j["durations"].append(end.get("duration_s"))
        if end.get("error"):
            j["errors"].append({"run_id": rid, "ts": end["ts"], "error": end["error"]})
        extra = {k: v for k, v in end.items()
                 if k not in ("ts", "run_id", "job", "event", "status", "duration_s", "error")}
        j["fields"].append({"run_id": rid, "ts": end["ts"], "status": end.get("status"),
                            "trigger": s.get("trigger"), "scheduled": prod, **extra})
    return {k: {**{x: v[x] for x in ("started", "ended", "orphaned", "in_progress", "errors")},
                "status": dict(v["status"]), "kinds": dict(v["kinds"]),
                "duration_s_scheduled": robust(v["durations"]), "runs": v["fields"][-5:]}
            for k, v in jobs.items()}


def log_signatures(window_events: list, baseline_events: list, limit: int = 40) -> list:
    """WARNING+ log lines grouped by normalized signature; `new` = never seen in the baseline period."""
    seen = {(e.get("job"), e.get("signature")) for e in baseline_events if e.get("event") == "log"}
    groups = defaultdict(list)
    for e in window_events:
        if e.get("event") == "log":
            groups[(e.get("job"), e.get("signature"))].append(e)
    rows = [{"job": job, "signature": sig, "count": len(es), "level": es[0].get("level"),
             "new": (job, sig) not in seen, "example": es[0].get("message", "")[:300], "first_ts": es[0]["ts"],
             "run_ids": sorted({x.get("run_id") for x in es if x.get("run_id")})[:5]}
            for (job, sig), es in groups.items()]
    rows.sort(key=lambda r: (not r["new"], r["level"] != "ERROR", -r["count"]))
    return rows[:limit]


def brief_signatures(briefs: dict, baseline_briefs: dict, limit: int = 40) -> list:
    """The desk brief's Notes carry its soft failures ('protection UNVERIFIED', 'analyst unavailable', ...)
    that never reach a log. Grouped the same way as log lines."""
    def notes(text: str) -> list:
        out, on = [], False
        for line in text.splitlines():
            if line.startswith("Notes:"):
                on = True
                continue
            if on and line.startswith("  - "):
                out.append(line[4:])
            elif on and line and not line.startswith(" "):
                break
        return out
    def sig(n: str) -> str:
        # "1 open slot" and "0 open slots" are one note (monitor 2026-12-18 counted the singular as new).
        return re.sub(r"\b([a-z]{3,}[^\W\d_s])s\b", r"\1", signature(n))
    seen = {sig(n) for t in baseline_briefs.values() for n in notes(t)}
    groups = defaultdict(list)
    for day, text in sorted(briefs.items()):
        for n in notes(text):
            groups[sig(n)].append((day, n))
    rows = [{"signature": sig, "count": len(v), "days": sorted({d for d, _ in v}), "new": sig not in seen,
             "example": v[0][1][:300]} for sig, v in groups.items()]
    rows.sort(key=lambda r: (not r["new"], -r["count"]))
    return rows[:limit]


def baseline_view(baseline_events: list, incident_days: set, start=None, days: int = 7, max_days: int | None = None,
                  min_runs: int = 0) -> dict:
    """The trailing baseline, incident days excluded. With `start`, `max_days` and `min_runs`, a baseline that keeps
    fewer than min_runs runs reaches back further in 7-day steps, up to max_days: on 2026-11-27 the 7-day window
    kept 1 day and 1 run after 22 incident days were excluded, so every deviation check was blind (monitor F-73,
    R-79); 21 days kept 23 runs. Without them, every event given is the window (the old behaviour)."""
    def view(span):
        cut = start - timedelta(days=span) if start is not None and span else None
        kept = [e for e in baseline_events if _ts(e).astimezone().date().isoformat() not in incident_days
                and (cut is None or _ts(e) >= cut)]
        return kept, sum(1 for e in kept if e.get("event") == "run_start")
    span = days if (start is not None and max_days) else None
    kept, runs = view(span)
    while span is not None and runs < min_runs and span < max_days:
        span = min(span + 7, max_days)
        kept, runs = view(span)
    return {"events": kept, "windows": len({_ts(e).astimezone().date() for e in kept}), "runs": runs,
            "days": span, "excluded_incident_days": sorted(incident_days)}


def compare_roles(window: dict, base: dict) -> dict:
    out = {}
    for role, w in window.items():
        b = base.get(role, {})
        out[role] = {m: delta(w.get(m, {}), b.get(m, {}))
                     for m in ("latency_s", "cost_usd", "input_tokens", "output_tokens", "input_chars")}
        if b.get("error_rate") is not None and w.get("error_rate") is not None:
            out[role]["error_rate"] = {"window": w["error_rate"], "baseline": b["error_rate"]}
        if b.get("coverage") is not None and w.get("coverage") is not None:
            out[role]["coverage"] = {"window": w["coverage"], "baseline": b["coverage"]}
    return out


def coverage_alarms(runs: dict, trading_days: set | None) -> list:
    """SEV2 for each weekday slot that a manual run covered: the job ran, so nothing was missed, but the schedule
    did not fire and would not have without a person (09-28, 09-29). A run the late desk job chained counts as
    scheduled; so does a run from before trigger was recorded."""
    alarms = []
    for job, r in runs.items():
        for x in r.get("matched", []):
            day = x["slot"][:10]
            if x.get("covered_by") in (None, "launchd", "chained"):
                continue
            if trading_days is not None and date.fromisoformat(day) not in trading_days:
                continue
            alarms.append({"key": f"{job}-manual-cover-{day}", "severity": "SEV2",
                           "title": f"The {job} job's {x['slot'][11:16]} slot on {day} did not fire; a manual run covered it",
                           "detail": f"Started by hand {x.get('late_min')} min after the slot. Check the Mac was on and "
                                     f"the job loaded: launchd does not run slots missed while the Mac is off."})
    return alarms


# An error that no retry fixes: the account cannot call the API. On 2026-10-17 the spend limit was reached and
# every role failed with "You have reached your specified API usage limits" - the desk would have bought nothing
# for two weeks (the analyst fails closed), and this monitor's own model call failed too. Nothing alarmed.
API_ACCESS = telemetry_API_ACCESS


def api_access_alarms(events: list) -> list:
    """One SEV1 per day on which any role was refused by the API for access, billing or limit reasons."""
    by_day: dict = {}
    for e in events or []:
        if e.get("event") == "llm_call" and (e.get("outcome") == "api_access" or (
                e.get("outcome") == "error" and API_ACCESS.search(str(e.get("error") or "")))):
            by_day.setdefault(str(e["ts"])[:10], []).append(e)
    return [{"key": f"api-access-{d}", "severity": "SEV1", "title": "Anthropic API refused requests (access or spend limit)",
             "detail": f"{len(es)} call(s) on {d} ({', '.join(sorted({str(x.get('role')) for x in es}))}): "
                       f"{str(es[0].get('error'))[:240]}. While this lasts the analyst is unavailable, so the desk buys "
                       f"nothing (exits and stops still run), and the monitor's analysis falls back to rules. Fix it in "
                       f"the Anthropic Console (Settings > Limits or Billing)."}
            for d, es in sorted(by_day.items())]


def month_spend(events: list) -> float:
    """API cost recorded this calendar month, model plus server tools, from llm_call events."""
    return round(sum((e.get("cost_usd") or 0) + (e.get("web_search_usd") or 0)
                     for e in events or [] if e.get("event") == "llm_call"), 2)


def spend_alarms(spent: float, budget: float | None, today: date) -> list:
    """SEV2 at 80% of the monthly budget (config budget.monthly_api_usd), SEV1 at 100%: the Console limit, if set
    near the budget, stops every role when reached."""
    if not budget or budget <= 0 or spent < 0.8 * budget:
        return []
    sev = "SEV1" if spent >= budget else "SEV2"
    return [{"key": f"spend-{sev}-{today:%Y-%m}", "severity": sev,
             "title": f"API spend ${spent:.2f} is {spent / budget:.0%} of the ${budget:.0f} monthly budget",
             "detail": "Raise budget.monthly_api_usd (and the Console limit) or cut calls; at the Console limit every "
                       "role fails and the desk stops buying until the month resets."}]


DOC_PATH = re.compile(r"(\.md$|^docs/)")


def docs_only(paths: list | None) -> bool:
    """True when every path is documentation (*.md, docs/), so nothing the desk executes differs. False for an
    empty or unknown list: a run behind main whose missing paths were not recorded is not assumed harmless."""
    return bool(paths) and all(DOC_PATH.search(str(p)) for p in paths)


def stale_checkout_alarms(events: list | None, notes: list | None = None) -> list:
    """A desk run that traded code other than main as last fetched. It was a brief note only, and on 2026-11-09 the
    desk traded from main 3 commits behind origin/main (audit 2026-11-14, monitor F-62): the replay assumes the
    rules on main. SEV1 when the checkout is not main at all (the wrong code entirely - GitHub Desktop has switched
    it before), SEV2 when it is main but behind (a merge not yet pulled). One alarm per day.
    On main and behind only by docs-only commits it is not an alarm: on 2026-11-30 a README commit raised the same
    SEV2, and its parity claim, as a trading-logic commit would (monitor F-74, R-80). That case is appended to
    `notes` instead, when given; the desk's own brief warning still asks for the pull."""
    out, seen = [], set()
    for e in events or []:
        if e.get("event") != "run_start" or e.get("job") != "desk" or not e.get("branch"):
            continue
        branch, behind, day = e["branch"], e.get("behind_main"), str(e["ts"])[:10]
        if (branch == "main" and not behind) or day in seen:
            continue
        seen.add(day)
        on_main = branch == "main"
        where = (f"main, {behind} commit{'s' if behind != 1 else ''} behind origin/main" if on_main
                 else ("a detached commit" if branch == "HEAD" else f"branch '{branch}'") + ", not main")
        missing = ((f" Missing: {'; '.join(e['missing_commits'])}." if e.get("missing_commits") else "")
                   + (f" Touching: {', '.join(e['missing_paths'])}." if e.get("missing_paths") else ""))
        if on_main and docs_only(e.get("missing_paths")):
            if notes is not None:
                notes.append({"key": f"desk-stale-docs-{day}", "severity": "SEV4",
                              "title": f"Desk traded from {where} (documentation only)",
                              "detail": f"run {e.get('run_id')} at {e['ts']} ran code {e.get('code')} from {where}. "
                                        "Only documentation was missing, so the code that traded matches main." + missing
                                        + " Pull before the next 13:40 run: git checkout main && git pull --ff-only."})
            continue
        out.append({"key": f"desk-stale-code-{day}", "severity": "SEV2" if on_main else "SEV1",
                    "title": f"Desk traded from {where}",
                    "detail": f"run {e.get('run_id')} at {e['ts']} ran code {e.get('code')} from {where}. Merged changes "
                              f"were not in the code that traded, and the parity replay assumes they were."
                              + missing + " Fix: git checkout main && git pull --ff-only before the next 13:40 run."})
    return out


def hard_alarms(runs: dict, jobs: dict, trading_days: set | None, events: list | None = None) -> list:
    """Conditions that escalate whether or not the model is reachable. The desk is the job that maintains
    exits and protective stops, so a missed, crashed or hung desk run is SEV1 on its own; so is a holding
    the desk reported without a broker-side stop, a kill-switch halt, and a daily email that did not go out.
    `events` are the window's telemetry, for the outcome fields each run_end carries."""
    alarms = []
    desk = runs.get("desk", {})
    for t in desk.get("missed", []):
        if trading_days is None or t.date() in trading_days:
            alarms.append({"key": f"desk-missed-{t.date()}", "severity": "SEV1",
                           "title": f"Desk job did not run for its {t:%a %Y-%m-%d %H:%M} slot",
                           "detail": "No run_start near the scheduled time. Exits, the kill switch and stop "
                                     "re-placement did not run that day. Stops placed on earlier days still stand "
                                     "at the broker, but a position whose entry filled that day has none - its "
                                     "bracket legs expired at the close. Likely cause: the Mac was asleep or off."})
    for r in jobs.get("desk", {}).get("errors", []):
        alarms.append({"key": f"desk-error-{r['run_id']}", "severity": "SEV1",
                       "title": "Desk job crashed", "detail": f"run {r['run_id']} at {r['ts']}: {r['error']}"})
    for r in jobs.get("desk", {}).get("orphaned", []):
        alarms.append({"key": f"desk-orphan-{r['run_id']}", "severity": "SEV1",
                       "title": "Desk job started and never finished",
                       "detail": f"run {r['run_id']} started {r['started']} with no run_end: killed, hung, or the "
                                 f"machine slept mid-run. Orders may be half-placed - check the broker."})
    for t in runs.get("report", {}).get("missed", []):
        if trading_days is None or t.date() in trading_days:
            alarms.append({"key": f"report-missed-{t.date()}", "severity": "SEV1",
                           "title": f"Daily report did not run for its {t:%a %Y-%m-%d %H:%M} slot",
                           "detail": "No email that day: its notes, manual actions and health summary were not sent."})
    for r in jobs.get("report", {}).get("errors", []):
        alarms.append({"key": f"report-error-{r['run_id']}", "severity": "SEV1", "title": "Daily report crashed",
                       "detail": f"run {r['run_id']} at {r['ts']}: {r['error']}. No email went out."})
    alarms += stale_checkout_alarms(events)
    ends = [e for e in events or [] if e.get("event") == "run_end"]
    for e in ends:
        if e.get("job") in ("desk", "stops") and e.get("stops_rejected"):
            # The broker accepted the stop, then rejected it overnight, so the holding traded without one until this
            # run put it back. 2026-11-09 and 2026-12-17 passed as ordinary re-placements, "0 unprotected".
            desk_run, n = e["job"] == "desk", e["stops_rejected"]
            alarms.append({"key": f"stop-rejected-{e['job']}-{str(e['ts'])[:10]}", "severity": "SEV1" if desk_run else "SEV2",
                           "title": f"{n} protective stop(s) rejected by the broker after it accepted them",
                           "detail": f"{e['job']} run {e.get('run_id')} at {e['ts']} found them gone. "
                                     + ("The holding(s) traded without a stop that session; the desk run re-placed them."
                                        if desk_run else "The morning check tried to put them back; see its notes.")})
        if e.get("job") == "stops" and (int(e.get("unprotected") or 0) + int(e.get("protection_unverified") or 0)):
            alarms.append({"key": f"stops-unprotected-{str(e['ts'])[:10]}", "severity": "SEV1",
                           "title": "The morning stop check left holding(s) without a verified stop",
                           "detail": f"run {e.get('run_id')} at {e['ts']}: {e.get('unprotected') or 0} without a stop, "
                                     f"{e.get('protection_unverified') or 0} it could not verify. The alert email names them."})
        if e.get("job") == "desk":
            bare = (int(e.get("unprotected") or 0) + int(e.get("protection_unverified") or 0)
                    + int(e.get("protection_mismatch") or 0))
            if bare:
                alarms.append({"key": f"desk-unprotected-{str(e['ts'])[:10]}", "severity": "SEV1",
                               "title": f"{bare} holding(s) without a verified broker-side stop",
                               "detail": f"desk run {e.get('run_id')} at {e['ts']} reported {e.get('unprotected') or 0} "
                                         f"holding(s) with no stop (or not for every share), "
                                         f"{e.get('protection_unverified') or 0} it could not verify and "
                                         f"{e.get('protection_mismatch') or 0} whose stop is larger than the position. "
                                         f"The brief's MANUAL ACTION notes name them; fix the stops at the broker."})
            if e.get("status") == "halted":
                alarms.append({"key": f"desk-halted-{e.get('halt_date') or str(e['ts'])[:10]}", "severity": "SEV1",
                               "title": "Kill switch halted trading",
                               "detail": f"{e.get('reason')}. Nothing trades until "
                                         + (f"{e['resume_on']} (automatic, as the backtest assumes) or --resume; "
                                            if e.get("resume_on") and not e.get("hard") else
                                            f"--resume{' --reset-hwm' if e.get('hard') else ''}; ")
                                         + f"{e.get('open_positions', 0)} position(s) still open at that run."})
        elif e.get("job") == "audit" and e.get("status") == "degraded":
            alarms.append({"key": f"audit-degraded-{e.get('run_id')}", "severity": "SEV2",
                           "title": "Weekly audit produced no usable audit",
                           "detail": f"run {e.get('run_id')} at {e['ts']}: the auditor was unavailable or its reply empty or "
                                     f"cut off; the week's email carried statistics only. Re-run: python audit.py --resend"})
        elif e.get("job") == "report" and e.get("email") == "failed":
            alarms.append({"key": f"report-email-{e.get('run_id')}", "severity": "SEV1",
                           "title": "Daily email failed to send",
                           "detail": f"run {e.get('run_id')} at {e['ts']}: {e.get('email_detail')}. The report is in "
                                     f"state/reports/; the next email will carry the changes this one missed."})
    alarms += api_access_alarms(events)
    return alarms


def render_config(mcfg: dict, report_to: str, root: str) -> str:
    """The prompt's Configuration block, filled from config.yaml's monitor section."""
    return yaml.safe_dump({
        "monitored_agents": mcfg.get("agents", []),
        "telemetry_sources": {
            "logs": f"{root}/state/telemetry/*.jsonl (event=log, WARNING and above) + state/launchd*.log",
            "traces": "unavailable - no tracing; run_id joins run_start, run_end, llm_call and log events of one job run",
            "metrics": "derived from state/telemetry (llm_call, agent_output, run_start/run_end)",
            "transcripts": "unavailable - prompts and full model responses are not stored; the desk brief "
                           "(state/briefs) and daily report (state/reports) are the closest record",
            "evals": "unavailable - no eval or golden-task suite exists",
            "change_log": "git commits since the window start (`commits`) and the commit this run is on "
                          "(`code_version`, '+dirty' with uncommitted edits); config.yaml values and code-file hashes "
                          "diffed against the previous monitor run (`changes`); installed launchd schedules",
        },
        "report_cadence": "weekdays, immediately before the 14:00 local daily report",
        "report_window": "since the previous monitor run (normally 24h; up to 7 days after a gap)",
        "baseline_window": (f"trailing {mcfg.get('baseline_days', 7)} days before the window, incident days excluded; "
                            f"up to {mcfg.get('baseline_max_days', mcfg.get('baseline_days', 7))} days while fewer than "
                            f"{mcfg.get('baseline_min_runs', 0)} runs remain"),
        "report_destination": f"{root}/state/monitor/reports/<date>.md; summary in the daily email",
        "state_store": f"{root}/state/monitor/state.json",
        "escalation": f"SEV1 only: immediate email to {report_to}",
        "permissions": {"can_open_prs": False, "can_create_issues": False},
    }, sort_keys=False, width=110)


def build_system_prompt(template: str, config_yaml: str) -> str:
    """Swap the template's placeholder Configuration block for the real one; the rest is used verbatim."""
    pat = re.compile(r"(## Configuration\s*\n+```yaml\n)(.*?)(\n```)", re.S)
    if not pat.search(template):
        raise ValueError("monitor prompt has no '## Configuration' yaml block to fill")
    return pat.sub(lambda m: m.group(1) + config_yaml.rstrip() + m.group(3), template, count=1)


SEVERITIES = ["SEV1", "SEV2", "SEV3", "SEV4"]

MONITOR_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["healthy", "degraded", "incident"]},
        "summary": {"type": "string"},
        "report_markdown": {"type": "string"},
        "findings": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string"}, "signature": {"type": "string"}, "title": {"type": "string"},
                "severity": {"type": "string", "enum": SEVERITIES},
                "trend": {"type": "string", "enum": ["new", "ongoing", "worsening", "improving"]},
                "agents": {"type": "array", "items": {"type": "string"}},
                "quiet_windows": {"type": "integer"},
            },
            "required": ["id", "signature", "title", "severity", "trend", "agents", "quiet_windows"],
            "additionalProperties": False}},
        "recommendations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string"}, "addresses": {"type": "array", "items": {"type": "string"}},
                "priority": {"type": "string", "enum": ["P1", "P2", "P3"]}, "title": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "applied", "not_applied", "unknown"]},
            },
            "required": ["id", "addresses", "priority", "title", "status"], "additionalProperties": False}},
        "resolved_finding_ids": {"type": "array", "items": {"type": "string"}},
        "escalate": {"type": "boolean"},
        "escalation_summary": {"type": "string"},
    },
    "required": ["status", "summary", "report_markdown", "findings", "recommendations", "resolved_finding_ids",
                 "escalate", "escalation_summary"],
    "additionalProperties": False,
}


PARK_AFTER = 3   # reviews in a row with no new evidence before a SEV3/SEV4 finding is parked


def parked(f: dict) -> bool:
    """A SEV3/SEV4 finding with no new evidence for PARK_AFTER reviews: kept open, listed in one line, left out of
    the daily email. New evidence resets quiet_windows and brings it back."""
    return f.get("severity") in ("SEV3", "SEV4") and int(f.get("quiet_windows") or 0) >= PARK_AFTER


WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def model_review_due(mcfg: dict, now: datetime, alarms: list, last_review: str | None, forced: bool = False,
                     failed_on: str | None = None) -> tuple:
    """(due, why). The model review was 37% of API spend ($0.63 a day) and 91% of its findings were SEV3/4; the
    hard alarms that matter are code and run every day regardless (engineering review 2026-10-17). With
    monitor.model_review_weekdays set it runs on those days, on any day a hard alarm fires, and at least weekly."""
    days = mcfg.get("model_review_weekdays")
    if forced:
        return True, "forced (--llm)"
    if days is None:
        return True, "daily"
    if alarms:
        return True, "a hard alarm was raised"
    if failed_on:
        return True, f"the model review due on {failed_on} did not complete"
    if now.weekday() in days:
        return True, "weekly review day"
    if not last_review or (now - datetime.fromisoformat(last_review)).days >= 7:
        return True, "no model review in the last 7 days"
    return False, (f"rules-only day: the model review runs {', '.join(WEEKDAYS[d] for d in days)} "
                   f"or when a hard alarm fires")


def fallback_report(payload: dict, reason: str, scheduled: bool = False) -> str:
    """Written when there is no model review: on a rules-only day (scheduled) or when the model call failed. The
    numbers and hard alarms still get written down."""
    w = payload["run"]
    alarms = payload.get("hard_alarms", [])
    sev1 = any(a.get("severity", "SEV1") == "SEV1" for a in alarms)
    if scheduled:
        status = "🔴 Incident" if sev1 else ("🟡 Alarm" if alarms else "🟢 No hard alarms")
        intro = (f"No model review today ({reason}). The hard alarms below are code and run every day; open findings "
                 f"from the last model review are carried forward unchanged.")
    else:
        status = "🔴 Incident" if alarms else "⚪ Unknown (analysis unavailable)"
        intro = (f"The monitor's analysis step failed ({reason}); this is the deterministic fallback. It lists the "
                 f"measured signals and hard alarms without diagnosis.")
    spend = payload.get("api_spend_month_to_date") or {}
    lines = [f"# Agent Reliability Report: {w['window_start']} to {w['window_end']}", "", "## Summary",
             f"Overall status: {status}", intro]
    if spend.get("usd") is not None:
        lines.append(f"API spend this month: ${spend['usd']:.2f}"
                     + (f" of a ${spend['budget_usd']:.0f} budget" if spend.get("budget_usd") else ""))
    lines += ["", "## Hard alarms"]
    lines += [f"- **{a['severity']}** {a['title']}: {a['detail']}" for a in alarms] or ["- none"]
    lines += ["", "## Jobs"]
    for job, r in payload["runs"].items():
        j = payload["jobs"].get(job, {})
        lines.append(f"- **{job}**: {len(r.get('matched', []))} of {len(r.get('matched', [])) + len(r.get('missed', []))} "
                     f"scheduled runs seen; statuses {j.get('status', {})}; orphaned {len(j.get('orphaned', []))}")
    for job, j in payload["jobs"].items():
        # Jobs without a slot check (the morning stop check, the audit) were left out, so the report never showed
        # the stop check at all (review 2026-12-22).
        if job in payload["runs"] or job == "monitor":
            continue
        # The latest run that checked stops: a skipped run (session closed, as at the 10:40 slot on a half day) carries
        # no counts, and taking it dropped them from the report (2026-12-24).
        last = next((r for r in reversed(j.get("runs") or []) if "checked" in r), {})
        extra = (f"; latest checked {last.get('checked', 0)}, restored {last.get('restored', 0)}, "
                 f"unprotected {last.get('unprotected', 0)}" if job == "stops" and "checked" in last else "")
        lines.append(f"- **{job}**: {j.get('ended', 0)} run(s); statuses {j.get('status', {})}; "
                     f"orphaned {len(j.get('orphaned', []))}{extra}")
    lines += ["", "## Agents (LLM roles)", "| Role | Calls | Error rate | p95 latency (s) | Cost | Coverage |",
              "|---|---|---|---|---|---|"]
    for role, s in payload["signals"].items():
        lines.append(f"| {role} | {s['calls']} | {s['error_rate']} | {s['latency_s'].get('p95', 'n/a')} | "
                     f"${s['cost_total_usd']:.2f} | {s['coverage']} |")
    if "parity" in payload:
        from . import parity
        lines += ["", *parity.markdown(payload["parity"])]
    lines += ["", "## Data coverage", *[f"- {k}: {v}" for k, v in payload["coverage"].items()]]
    return "\n".join(lines)


def summary_for_email(result: dict, report_rel: str, analysis: str, reviewed_on: str | None = None) -> dict:
    """What the daily email shows: status, findings and recommendations, and where the full report is.
    quiet_windows rides along so the email can leave parked findings out (it was dropped here, so nothing ever
    parked, 2026-10-29); reviewed_on is the model review the findings come from, so a rules-only day's email does
    not present last Friday's numbers as today's."""
    return {
        "date": date.today().isoformat(), "status": result.get("status", "unknown"), "analysis": analysis,
        "summary": result.get("summary", ""), "report": report_rel, "reviewed_on": reviewed_on,
        "findings": [{"id": f["id"], "severity": f["severity"], "title": f["title"], "trend": f.get("trend", ""),
                      "quiet_windows": f.get("quiet_windows")}
                     for f in sorted(result.get("findings", []), key=lambda f: f["severity"])],
        "recommendations": [{"id": r["id"], "priority": r["priority"], "title": r["title"]}
                            for r in result.get("recommendations", []) if r.get("status") == "open"],
    }
