"""Email display fixes from the 2026-12-08 review: exit orders, movers at the close, symbol-level news flags."""
from desk.report import at_close, build_report, holdings_at_close, movers
from desk.report_html import build_html
import pandas as pd


def _pos(sym, day, total, price):
    return {"symbol": sym, "qty": 39.0, "price": price, "entry_price": 175.05, "day_pct": day, "total_pct": total,
            "stop": 152.76}


def test_movers_use_the_official_close_like_the_holdings_table():
    closes = pd.DataFrame({"TGT": [178.70, 173.68], "ROIV": [45.93, 46.60]},
                          index=pd.to_datetime(["2026-12-07", "2026-12-08"]))
    positions = [_pos("TGT", -0.0319, -0.0117, 173.00), _pos("ROIV", 0.0146, -0.0021, 46.50), _pos("NEW", 0.05, 0.05, 10.0)]
    h = holdings_at_close(positions, closes, 1000.0)
    marked = {p["symbol"]: p for p in at_close(positions, h)}
    assert marked["TGT"]["price"] == 173.68 and abs(marked["TGT"]["day_pct"] - (173.68 / 178.70 - 1)) < 1e-12
    assert marked["NEW"]["day_pct"] == 0.05                       # no closing bar: the broker's figures stay
    assert "TGT" not in [p["symbol"] for p in movers(list(marked.values()))["notable"]]   # -2.81%, under 3%


def _ctx():
    return {"day": pd.Timestamp("2026-12-08").date(), "now": pd.Timestamp("2026-12-08 14:00"), "equity": 1000.0,
            "day_pl": 0.0, "day_pct": 0.0, "cash": 1000.0, "positions": [], "unrealized": 0.0, "closed_today": [],
            "staged": [{"side": "sell", "symbol": "LTH", "qty": 126, "limit": 0.0, "stop": 0.0, "note": "analyst REMOVE"},
                       {"side": "buy", "symbol": "TGT", "qty": 39, "limit": 177.14, "stop": 153.97, "note": "rank 4"}],
            "perf": [], "movers": {"notable": [], "rest": 0}, "quote_links": {}, "changes": [],
            "news": [{"symbol": "LTH", "headline": "Jefferies Adjusts Price Target on Life Time Group to $75",
                      "age_h": 3.0, "url": None, "source": "x", "flags": ["offering"]}],
            "holdings": {"rows": [], "pnl": 0.0}, "moves_plain": {}}


def test_text_email_shows_a_market_exit_and_flags_the_name_not_the_headline():
    text = build_report(_ctx())
    assert "SELL LTH   x126  limit   market  stop        -  analyst REMOVE" in text
    assert "limit   177.14  stop   153.97" in text
    assert "[offering]" not in text
    assert "LTH flagged in today's headlines: offering" in text


def test_html_email_puts_the_flag_under_the_ticker():
    html = build_html(_ctx())
    flag = html.index(">offering</span>")
    assert flag < html.index("Jefferies Adjusts")
