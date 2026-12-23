"""The morning stop check: every holding should have a live stop at the broker once the session is open.

The desk places GTC stops after the close, and the broker can accept one then reject it before the next open:
2 of 29 were (GKOS 2026-11-09, MSI 2026-12-17). The desk saw the gap only at its next run, after a full session bare.
This re-places a missing stop at the level on record. It never sells, never moves a resting stop, and never writes
state.json, which the desk owns.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime

from . import telemetry
from .state import STATE_DIR, atomic_write_text

log = logging.getLogger("desk.stops")
CHECK_FILE = STATE_DIR / "stop_check.json"
REJECTED = "the broker had rejected the previous one"
MORNING = "morning stop check"


def rejected_text(order) -> str:
    """The tail of a re-placement note when the stop was lost to a rejection, "" otherwise."""
    if order is None:
        return ""
    placed = getattr(order, "created_at", None)
    when = f" (placed {placed.astimezone():%Y-%m-%d %H:%M})" if placed else ""
    return f" - {REJECTED}{when}, so the holding had no stop until now"


def check(st: dict, broker, dry_run: bool = False, settle: float = 5.0) -> dict:
    """{'checked', 'restored', 'rejected', 'unprotected', 'unverified', 'notes'} for the holdings at the broker."""
    out = {"checked": 0, "restored": [], "rejected": [], "unprotected": [], "unverified": [], "notes": []}

    def problem(kind: str, sym: str, text: str) -> None:
        out[kind].append(sym)
        out["notes"].append(f"{sym}: {text}")

    for sym, held in broker.positions().items():
        pos = st["positions"].get(sym)
        if pos is None or pos.get("stop") is None or held["qty"] < 1:
            continue                      # no level on record: the desk run adopts these and asks for a stop
        out["checked"] += 1
        stop = float(pos["stop"])
        legs = broker.live_exit_orders(sym)
        if legs.get("error"):
            problem("unverified", sym, "could not read its orders from the broker - check its stop there")
            continue
        if legs["stop"] is not None or legs["close"] is not None:
            continue                      # protected, or already being sold
        if legs.get("rejected") is not None:
            out["rejected"].append(sym)
        price = float(held.get("current_price") or 0)
        if price and price <= stop:
            # A sell stop above the market is refused. Selling is the desk's decision: it closes a breached holding.
            problem("unprotected", sym, f"NO STOP at the broker and the price {price:.2f} is already at or below its "
                                        f"stop {stop:.2f} - sell it at the broker, or the 13:40 desk run will")
            continue
        try:
            broker.submit_exit_protection(sym, int(held["qty"]), stop, pos.get("target"))
            if not dry_run:
                time.sleep(settle)        # accepted is not resting: read it back before calling it restored
                if broker.live_exit_orders(sym).get("stop") is None:
                    raise RuntimeError("the broker accepted it but it is not resting")
        except Exception as e:
            log.error("stop for %s not restored: %s", sym, telemetry.redact(str(e)))
            problem("unprotected", sym, f"NO STOP at the broker and re-placing it at {stop:.2f} failed "
                                        f"({type(e).__name__}: {telemetry.redact(str(e))[:160]}) - place it at the broker")
            continue
        problem("restored", sym, f"stop was missing; re-placed at {stop:.2f} (GTC)" + rejected_text(legs.get("rejected")))
    return out


def load(today: date) -> dict:
    """Today's saved result, or {}."""
    try:
        d = json.loads(CHECK_FILE.read_text())
        return d if d.get("date") == today.isoformat() else {}
    except Exception:
        return {}


def save(today: date, res: dict) -> list:
    """Add this check to the day's file; returns the notes no earlier check today had, so an unresolved problem is
    emailed once rather than at every slot."""
    prev = load(today)
    old = prev.get("notes") or []
    key = lambda n: (n.split(":")[0], telemetry.signature(n))  # noqa: E731 - the same problem at a new price is not new
    seen = {key(n) for n in old}
    new = [n for n in res["notes"] if key(n) not in seen]
    atomic_write_text(CHECK_FILE, json.dumps({
        "date": today.isoformat(), "last": datetime.now().astimezone().isoformat(timespec="seconds"),
        "runs": int(prev.get("runs") or 0) + 1, "checked": res["checked"], "notes": old + new}, indent=1))
    return new


def brief_lines(today: date, scheduled: bool) -> list:
    """What the morning check did, for the desk brief. Silent when the job is not installed."""
    d = load(today)
    if d:
        # A clean morning is said too: silence read the same as a check that never ran (review 2026-12-22).
        runs = int(d.get("runs") or 0)
        return [f"{MORNING}: {n}" for n in d.get("notes") or []] or [
            f"{MORNING}: {runs} run{'s' if runs != 1 else ''}, {d.get('checked', 0)} holding(s), every stop in place"]
    if not scheduled:
        return []
    return [f"{MORNING} did not run today (the Mac was probably asleep); this run checks the stops"]
