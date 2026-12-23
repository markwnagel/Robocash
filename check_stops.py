#!/usr/bin/env python
"""Morning stop check: re-place any protective stop the broker dropped overnight (desk/stops.py).

  python check_stops.py            check, and re-place what is missing
  python check_stops.py --dry-run  report only; submits, saves and emails nothing

launchd job com.alpaca-desk.stops runs it on weekday mornings, several times because nothing wakes the Mac for it;
a repeat finds the stops in place and does nothing. Emails only when a stop was missing or could not be verified.
"""
from __future__ import annotations

import argparse
import logging
from datetime import date

from alpaca.trading.client import TradingClient

from desk import stops, telemetry
from desk.config import alpaca_keys, load_config, release, require_paper
from desk.execution import Broker
from desk.notify import send_email
from desk.state import account_change, load_state

log = logging.getLogger("desk.stops")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report only; submit, save and email nothing")
    args = ap.parse_args()
    cfg, today = load_config(), date.today()
    telemetry.note(dry_run=args.dry_run, release=release(cfg)["name"])
    broker = Broker(TradingClient(*alpaca_keys(), paper=require_paper(cfg)), dry_run=args.dry_run)
    if not broker.is_trading_day(today) or not broker.market_open():
        log.info("the session is not open; nothing to check")
        telemetry.note(status="skipped", reason="session not open")
        return
    st = load_state()
    changed = account_change(st, broker.account().get("account_number"))
    if changed:
        log.error(changed)
        telemetry.note(status="blocked", reason="account changed")
        return
    res = stops.check(st, broker, dry_run=args.dry_run)
    log.info("%d holding(s) checked: %s", res["checked"], "; ".join(res["notes"]) or "every stop is in place")
    telemetry.note(checked=res["checked"], restored=len(res["restored"]), stops_rejected=len(res["rejected"]),
                   unprotected=len(res["unprotected"]), protection_unverified=len(res["unverified"]),
                   symbols=sorted({n.split(":")[0] for n in res["notes"]}))
    if args.dry_run:
        return
    for sym in res["rejected"]:
        telemetry.order_event("stop_rejected", sym, restored=sym in res["restored"])
    new = stops.save(today, res)             # saved on clean runs too: the desk brief reports the morning either way
    if new:
        bad = res["unprotected"] or res["unverified"]
        telemetry.note(email=send_email("TeamRobo ALERT: " + ("a holding may have no stop" if bad else "missing stop re-placed"),
                                        "\n\n".join(new), cfg))


if __name__ == "__main__":
    telemetry.run_job("stops", main)
