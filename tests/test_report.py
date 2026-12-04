"""Daily report: performance windows, change detection, movers, news, rendering."""
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from desk.report import (baselines, build_report, diff_fingerprint, fallback_summary, inception, movers,
                         notable_news, performance, plain_summaries)


NOW = datetime(2026, 9, 17, 14, 0, tzinfo=timezone(timedelta(hours=-7), "PDT"))


def _series(pairs):
    return pd.Series([v for _, v in pairs], index=pd.to_datetime([d for d, _ in pairs]))


def test_inception_is_the_last_flat_point_before_the_first_trade():
    # Funded Friday, first fill Tuesday: SPY must not be credited with Mon-Tue moves the desk missed.
    eq = _series([("2026-09-11", 10000.0), ("2026-09-14", 10000.0), ("2026-09-15", 10120.0)])
    assert inception(eq) == date(2026, 9, 14)
    assert inception(_series([("2026-09-11", 10000.0), ("2026-09-14", 10000.0)])) == date(2026, 9, 11)


def test_performance_measures_desk_and_spy_from_the_same_dates():
    eq = _series([("2026-09-14", 10000.0), ("2026-09-15", 10100.0), ("2026-09-17", 10200.0)])
    spy = _series([("2026-09-14", 100.0), ("2026-09-15", 101.0), ("2026-09-17", 102.0)])
    rows = {r["period"]: r for r in performance(eq, spy, date(2026, 9, 17))}
    inc = rows["Since inception"]
    assert inc["from"] == date(2026, 9, 14)
    assert abs(inc["desk_pct"] - 0.02) < 1e-9
    assert abs(inc["spy_pct"] - 0.02) < 1e-9
    assert abs(inc["diff_pct"]) < 1e-9
    assert set(rows) == {"Since inception", "This week", "This month", "Year to date"}
    # No SPY data: the desk number still reports, the comparison is dropped rather than faked.
    assert performance(eq, pd.Series(dtype=float), date(2026, 9, 17))[0]["spy_pct"] is None
    assert performance(pd.Series(dtype=float), spy, date(2026, 9, 17)) == []


def test_week_baseline_is_the_session_before_monday():
    b = baselines(date(2026, 9, 17), date(2020, 1, 1))          # a Thursday
    assert b["This week"] == date(2026, 9, 13)                   # Sunday -> asof picks Friday's close
    assert b["This month"] == date(2026, 8, 31)
    assert b["Year to date"] == date(2025, 12, 31)
    # Periods that predate the account are clamped to inception.
    assert baselines(date(2026, 9, 17), date(2026, 9, 14))["Year to date"] == date(2026, 9, 14)


def test_diff_fingerprint_reports_settings_and_code():
    old = {"config": {"facts.exclude_earnings_within_days": 21, "analyst.model": "claude-opus-5"},
           "code": {"desk/risk.py": "aaa", "desk/facts.py": "bbb"}}
    new = {"config": {"facts.exclude_earnings_within_days": 5, "analyst.model": "claude-opus-5",
                      "exits.trail_atr_multiple": 2},
           "code": {"desk/risk.py": "aaa", "desk/facts.py": "ccc", "desk/report.py": "ddd"}}
    lines = diff_fingerprint(old, new)
    assert "setting facts.exclude_earnings_within_days: 21 -> 5" in lines
    assert "setting exits.trail_atr_multiple: <unset> -> 2" in lines
    assert "code desk/facts.py: edited" in lines
    assert "code desk/report.py: added" in lines
    assert not any("risk.py" in ln for ln in lines)          # unchanged files stay silent
    assert diff_fingerprint({}, new) == []                   # first ever run reports nothing


def test_diff_fingerprint_says_only_what_changed_inside_a_setting():
    agents = [{"name": "red-team", "purpose": "Bear case per candidate and holding. " * 3, "slos": {"max_turns": 6}},
              {"name": "analyst", "purpose": "Veto-only review.", "slos": {"max_turns": 6}}]
    edited = [dict(agents[1]), {**agents[0], "purpose": "Bear case per buy candidate only. " * 3}]   # reordered too
    old = {"config": {"monitor.agents": agents, "release.since": "2026-10-16"}}          # as saved: a string
    new = {"config": {"monitor.agents": edited, "release.since": date(2026, 10, 16)}}    # as YAML reads it
    assert diff_fingerprint(old, new) == ["setting monitor.agents red-team.purpose: changed"]
    edited[1]["slos"] = {"max_turns": 4}
    edited.append({"name": "new-agent"})
    lines = diff_fingerprint(old, new)
    assert "setting monitor.agents red-team.slos.max_turns: 6 -> 4" in lines
    assert "setting monitor.agents new-agent: added" in lines
    assert all(len(ln) < 160 for ln in lines)
    big = {"config": {"x.y": "a" * 500}}
    assert diff_fingerprint({"config": {}}, big) == ["setting x.y: <unset> -> " + "a" * 77 + "..."]


def test_movers_falls_back_when_nothing_moved_much():
    quiet = [{"symbol": "A", "day_pct": 0.001}, {"symbol": "B", "day_pct": -0.004}, {"symbol": "C", "day_pct": 0.002}]
    assert len(movers(quiet)["notable"]) == 2
    loud = quiet + [{"symbol": "D", "day_pct": 0.09}]
    m = movers(loud)
    assert [p["symbol"] for p in m["notable"]] == ["D"] and m["rest"] == 3


def test_notable_news_prefers_flagged_then_fresh():
    facts = {
        "A": {"headlines": [{"headline": "quiet day", "age_h": 2.0, "source": "x"}]},
        "B": {"cls_offering": True, "headlines": [{"headline": "share sale", "age_h": 20.0, "source": "x"}]},
        "C": {"headlines": [{"headline": "ancient", "age_h": 400.0, "source": "x"}]},
        "D": {},
    }
    out = notable_news(facts, ["A", "B", "C", "D"])
    assert [n["symbol"] for n in out] == ["B", "A"]           # flagged first, then fresh; stale and empty dropped
    assert out[0]["flags"] == ["offering"]


JARGON = ("volatility", "implied", "iv/rv", "atr", "momentum", "severity", "catalyst", "basis point")


def test_fallback_summary_explains_every_exit_reason_in_plain_words():
    # Each string run_daily.py can write must map to a sentence; an unmapped reason would ship a sale
    # with no explanation under it.
    for reason in ("analyst REMOVE: severity 0.72 unpaid tail", "max hold 60d", "signal decay",
                   "pre-earnings exit (3 trading days to report)", "KILL SWITCH: drawdown 15%",
                   "regime: SPY below its MA (or VIX high) -> cash",
                   "stop 20.10 breached (no live broker order)", "bracket/stop/target", "closed at broker"):
        s = fallback_summary("sold", {"exit_reason": reason, "pnl": -22.59, "hold_days": 3})
        assert s.endswith("lost $22.59.") and len(s.split(". ")) <= 2
        assert not any(j in s.lower() for j in JARGON), (reason, s)
    assert "no longer held" in fallback_summary("sold", {"exit_reason": "analyst REMOVE: x", "pnl": 0,
                                                         "hold_days": 1})
    assert "Held 1 day," in fallback_summary("sold", {"exit_reason": "max hold 60d", "pnl": 5, "hold_days": 1})


def test_fallback_summary_reads_the_rank_and_size_decision_off_a_buy():
    s = fallback_summary("bought", {"thesis": "rank 4, 6m mom 214%, 20d 21% | analyst REDUCE: blah"}, 0.75)
    assert "ranked 4 out of the ~800" in s and "214% over 6 months" in s and "21% in the past month" in s
    assert "smaller stake" in s                       # a REDUCE that shrank the buy reaches the reader
    # reduce_factor 1.0 (since 2026-10-17): the REDUCE was recorded, the buy was full size (BRZE, 2026-12-02)
    assert "smaller stake" not in fallback_summary("bought", {"thesis": "rank 4, 6m mom 214%, 20d 21% | analyst REDUCE: blah"})
    s = fallback_summary("bought", {"thesis": "rank 5, 12m mom 77%, 20d 29% | cash-limited: 2 of 151 shares"})
    assert "smaller stake than usual: we only had the cash for 2 of the 151 shares" in s
    assert "smaller stake" not in fallback_summary("bought", {"thesis": "rank 4, 6m mom 214%, 20d 21%"})
    assert fallback_summary("bought", {"thesis": ""})  # a thesis-less adopted position still says something


def test_trim_never_ships_half_a_sentence():
    from desk.report import trim_text
    assert trim_text("One. Two. Three.") == "One. Two."                   # third sentence dropped
    assert trim_text("  spaced\n out.  ") == "spaced out."
    long_one = "We sold because " + "the price moved a very long way " * 20 + "today."
    out = trim_text(long_one)
    assert len(out) <= 303 and out.endswith("...")
    assert not out.rstrip(".").endswith(" ") and "  " not in out      # cut at a word, not mid-word
    assert trim_text("") == ""


def test_plain_summaries_falls_back_when_no_model_is_configured():
    moves = [{"kind": "sold", "symbol": "HUM", "exit_reason": "max hold 60d", "pnl": -22.59, "hold_days": 3},
             {"kind": "bought", "symbol": "DELL", "thesis": "rank 4, 6m mom 214%, 20d 21%"}]
    out = plain_summaries(moves, {"report": {}})
    assert set(out) == {"sold:HUM", "bought:DELL"}
    assert "reached the limit" in out["sold:HUM"] and "ranked 4" in out["bought:DELL"]
    assert plain_summaries([], {"report": {"summary_model": "claude-sonnet-5"}}) == {}


def test_build_report_covers_every_requested_section():
    text = build_report({
        "day": date(2026, 9, 17), "equity": 10195.82, "day_pl": 173.10, "day_pct": 0.0173, "cash": 5907.71,
        "positions": [{"symbol": "UMC", "qty": 45, "price": 24.5, "entry_price": 21.85, "day_pct": 0.087,
                       "total_pct": 0.121, "stop": 20.1, "filled_today": False}],
        "unrealized": 218.41,
        "closed_today": [{"symbol": "HUM", "qty": 1, "exit_price": 382.46, "pnl": -22.59, "pnl_pct": -0.0558,
                          "hold_days": 3, "exit_reason": "analyst REMOVE"}],
        "staged": [{"side": "buy", "symbol": "AMD", "qty": 1, "limit": 523.99, "stop": 481.08, "note": "rank 3"}],
        "perf": [{"period": "Since inception", "from": date(2026, 9, 14), "desk_pct": 0.0196,
                  "spy_pct": 0.0068, "diff_pct": 0.0128}],
        "movers": {"notable": [{"symbol": "UMC", "day_pct": 0.087, "total_pct": 0.121, "price": 24.5, "stop": 20.1}], "rest": 5},
        "news": [{"symbol": "UMC", "headline": "chip demand", "age_h": 5.0, "source": "x", "flags": []}],
        "changes": ["setting facts.exclude_earnings_within_days: 21 -> 5"],
        "halted": None, "notes": ["regime risk-on"], "now": NOW,
        "moves_plain": {"sold:HUM": "We closed it early because the reason we bought it stopped holding."},
    })
    for heading in ("RESULTS TODAY", "ORDERS WORKING", "NOTABLE MOVES", "NOTABLE NEWS",
                    "PERFORMANCE VS SPY", "CHANGES TO MODELS"):
        assert heading in text
    assert "sold HUM" in text and "-5.58%" in text
    assert "AMD" in text and "523.99" in text
    assert "+1.96%" in text and "+0.68%" in text
    assert "21 -> 5" in text
    assert "Not investment advice" in text
    assert "the reason we bought it stopped holding" in text     # the plain summary reaches the reader
    assert "14:00 PDT" in text and "will differ" in text          # snapshot time is stated, not implied


def test_build_report_handles_an_empty_halted_account():
    text = build_report({
        "day": date(2026, 9, 17), "equity": 8400.0, "day_pl": -900.0, "day_pct": -0.097, "cash": 8400.0,
        "positions": [], "unrealized": 0.0, "closed_today": [], "staged": [], "perf": [],
        "movers": {"notable": [], "rest": 0}, "news": [], "changes": [],
        "halted": "drawdown 16% from high-water mark", "notes": [],
    })
    assert "HALTED" in text and "no positions closed" in text
    assert "none since the last report" in text and "not enough history yet" in text


def _ctx(**over):
    base = {
        "day": date(2026, 9, 17), "equity": 10195.82, "day_pl": 173.10, "day_pct": 0.0173, "cash": 5907.71,
        "positions": [{"symbol": "UMC", "qty": 45, "price": 24.5, "entry_price": 21.85, "day_pct": 0.087,
                       "total_pct": 0.121, "stop": 20.1, "filled_today": False},
                      {"symbol": "DELL", "qty": 1, "price": 586.94, "entry_price": 569.83, "day_pct": 0.03,
                       "total_pct": 0.03, "stop": 496.03, "filled_today": True}],
        "unrealized": 218.41,
        "closed_today": [{"symbol": "HUM", "qty": 1, "exit_price": 382.46, "pnl": -22.59, "pnl_pct": -0.0558,
                          "hold_days": 3, "exit_reason": "analyst REMOVE: policy risk"}],
        # The summary is model-written prose built from headlines: the escaping guarantee has to hold here.
        "moves_plain": {"sold:HUM": "We closed it early. <script>alert(1)</script>",
                        "bought:DELL": "It was the 4th strongest name we screen."},
        "now": NOW,
        "staged": [{"side": "buy", "symbol": "AMD", "qty": 1, "limit": 523.99, "stop": 481.08, "note": "rank 3"},
                   {"side": "sell", "symbol": "TXG", "qty": 6, "limit": 0.0, "stop": 0.0, "note": "exit"}],
        "perf": [{"period": "Since inception", "from": date(2026, 9, 15), "desk_pct": 0.0196,
                  "spy_pct": 0.0070, "diff_pct": 0.0126}],
        "movers": {"notable": [{"symbol": "UMC", "day_pct": 0.087, "total_pct": 0.121, "price": 24.5, "stop": 20.1}],
                   "rest": 4},
        "news": [{"symbol": "UMC", "headline": "chip demand rises", "age_h": 5.0, "source": "x", "flags": ["offering"]}],
        "changes": ["setting facts.exclude_earnings_within_days: 21 -> 5"], "halted": None, "notes": ["regime risk-on"],
    }
    base.update(over)
    return base


def test_html_report_is_self_contained_and_escaped():
    from desk.report_html import build_html
    html = build_html(_ctx())
    assert html.startswith("<!doctype html>") and html.rstrip().endswith("</html>")
    # Email clients strip these: nothing may depend on them. Links are fine; loading anything remote is not.
    for banned in ("<script", "<link", "<img", "src=", "url(", "position:", "display:flex", "@media"):
        assert banned not in html, banned
    # Untrusted text (headlines, analyst prose) must be escaped, not rendered.
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    # No raw entity leaks through the escaper into a number cell.
    assert "&amp;mdash;" not in html and "&amp;#" not in html


def test_html_report_shows_the_numbers_and_colours_them():
    from desk.report_html import NEG, POS, build_html
    html = build_html(_ctx())
    for want in ("$10,195.82", "+1.73%", "+1.96%", "+0.70%", "+1.26%", "HUM", "-5.58%", "AMD", "523.99",
                 "21 -&gt; 5", "4 other holdings moved less than 3%"):
        assert want in html, want
    assert POS in html and NEG in html                      # gains and losses are coloured differently
    assert "market" in html                                 # the sell order has no limit price
    assert "TeamRobo daily 2026-09-17" in html
    assert "4th strongest name" in html                     # a buy is explained, not just listed
    assert "14:00 PDT" in html


def test_html_report_handles_an_empty_halted_account():
    from desk.report_html import build_html
    html = build_html(_ctx(positions=[], closed_today=[], staged=[], perf=[], movers={"notable": [], "rest": 0},
                           news=[], changes=[], notes=[], unrealized=0.0, halted="drawdown 16%"))
    assert "HALTED" in html and "drawdown 16%" in html
    assert "not enough history yet" in html and "no orders resting" in html
    assert "no change to config, models or code" in html


def test_staged_orders_show_whole_shares_and_never_cut_a_word():
    """The 09-17 email read 'BUY HPE x6.0' and ended the note '...$16.1M of 30-day insider sel'."""
    from desk.report_html import build_html
    note = ("rank 7, 6m mom 159%, 20d 15% | analyst REDUCE: Missing earnings date that plausibly lands at the "
            "tail of a 60-day hold, 84% realized vol against a stop only ~13% away, and $16.1M of 30-day insider "
            "selling across several officers in the last month.")
    ctx = _ctx(staged=[{"side": "buy", "symbol": "HPE", "qty": 6.0, "limit": 61.35, "stop": 52.79, "note": note}])
    text, html = build_report(ctx), build_html(ctx)
    line = next(ln for ln in text.splitlines() if "HPE" in ln and "limit" in ln)
    assert "x6 " in line and "x6.0" not in line
    shown = line.split("52.79", 1)[1].strip()
    words = set(note.replace("...", "").split())
    assert shown.endswith("...") and all(w in words for w in shown.rstrip(".").split()), shown
    assert "insider sel " not in text and "insider sel..." not in html


def test_a_trim_is_reported_as_a_partial_sale_not_a_closed_position(tmp_path, monkeypatch):
    """Selling 3 of 45 UMC shares to get back under the cap must not read 'we closed the position'."""
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import report_daily
    monkeypatch.setattr(report_daily, "STATE_DIR", tmp_path)
    order = SimpleNamespace(side=SimpleNamespace(value="sell"), symbol="UMC", filled_avg_price=24.10,
                            filled_qty="3", qty="3", filled_at=datetime(2026, 9, 25, 13, 30, tzinfo=timezone.utc))
    st = {"positions": {"UMC": {"entry_price": 21.85, "entry_date": "2026-09-14"}}}
    row = report_daily.closed_today(date(2026, 9, 25), [order], st, {"UMC"})[0]
    assert row["qty"] == 3 and row["exit_reason"].startswith("partial sale")
    s = fallback_summary("sold", row)
    assert "part of the position" in s and "closed" not in s
    # Fully gone from the account: still an ordinary broker-side close.
    assert report_daily.closed_today(date(2026, 9, 25), [order], st, set())[0]["exit_reason"] == "closed at broker"


def test_manual_actions_lead_the_email():
    from desk.report_html import build_html
    ctx = _ctx(manual=["UMC is 10.6% of equity, above the 10% cap - sell 3 share(s) to get back under"])
    text, html = build_report(ctx), build_html(ctx)
    assert text.index("NEEDS YOUR ACTION") < text.index("RESULTS TODAY") and "sell 3 share(s)" in text
    assert html.index("Needs your action") < html.index("Performance vs SPY")


def test_news_headlines_link_to_their_articles_safely():
    """Headlines and URLs come from an outside feed: only plain http(s) addresses become links, escaped."""
    from desk.report import notable_news
    from desk.report_html import build_html
    facts = {"UMC": {"headlines": [{"headline": "UMC ships 3nm", "age_h": 4.0, "source": "benzinga",
                                    "url": "https://www.benzinga.com/news/26/09/umc?a=1&b=2"}]}}
    news = notable_news(facts, ["UMC"])
    assert news[0]["url"] == "https://www.benzinga.com/news/26/09/umc?a=1&b=2"
    html = build_html(_ctx(news=news))
    assert '<a href="https://www.benzinga.com/news/26/09/umc?a=1&amp;b=2"' in html and ">UMC ships 3nm</a>" in html
    for bad in ("javascript:alert(1)", "data:text/html,x", 'https://x.com/" onclick="alert(1)', "", None):
        item = [{"symbol": "UMC", "headline": "Headline <b>", "age_h": 1.0, "source": "x", "flags": [], "url": bad}]
        out = build_html(_ctx(news=item))
        assert "Headline &lt;b&gt;" in out and "javascript:" not in out and "onclick" not in out
        assert "<a href" not in out.split("Notable news")[1].split("Changes to")[0]


def test_quote_links_only_for_verified_exchanges():
    from desk.report import quote_url
    assert quote_url("UMC", "NYSE") == "https://www.google.com/finance/quote/UMC:NYSE"
    assert quote_url("AMD", "NASDAQ") == "https://www.google.com/finance/quote/AMD:NASDAQ"
    assert quote_url("SPY", "ARCA") == "https://www.google.com/finance/quote/SPY:NYSEARCA"     # Alpaca's code
    for exch in ("AMEX", "BATS", "OTC", "", None):          # unverified mapping: no link beats a wrong one
        assert quote_url("XYZ", exch) is None
    assert quote_url("BRK.B", "NYSE") is None and quote_url("A<b>", "NYSE") is None


def test_holdings_are_marked_at_the_official_close():
    from desk.report import holdings_at_close
    idx = pd.to_datetime(["2026-09-23", "2026-09-24"])
    closes = pd.DataFrame({"UMC": [24.00, 24.07], "TXG": [85.0, 86.0]}, index=idx)
    positions = [  # 'price' is the live after-hours print; it must not be used when a close exists
        {"symbol": "TXG", "qty": 6, "price": 99.0, "entry_price": 80.0, "stop": 66.75},
        {"symbol": "UMC", "qty": 45, "price": 25.0, "entry_price": 21.85, "stop": 20.10},
        {"symbol": "NEW", "qty": 2, "price": 50.0, "entry_price": 50.0, "stop": None},     # no bar yet
    ]
    h = holdings_at_close(positions, closes, cash=5000.0)
    by = {r["symbol"]: r for r in h["rows"]}
    assert by["UMC"]["close"] == 24.07 and by["UMC"]["value"] == pytest.approx(45 * 24.07)
    assert by["UMC"]["day_pct"] == pytest.approx(24.07 / 24.00 - 1)
    assert by["TXG"]["pnl"] == pytest.approx(6 * 6.0) and not by["TXG"]["live_mark"]
    assert by["NEW"]["live_mark"] and by["NEW"]["close"] == 50.0 and by["NEW"]["day_pct"] is None
    assert h["equity"] == pytest.approx(5000 + 45 * 24.07 + 6 * 86 + 100)
    assert sum(r["weight"] for r in h["rows"]) == pytest.approx(h["invested"] / h["equity"])
    assert [r["symbol"] for r in h["rows"]] == ["UMC", "TXG", "NEW"]           # largest first
    assert str(h["asof"]) == "2026-09-24"


def test_email_lists_holdings_and_links_every_ticker():
    from desk.report import holdings_at_close
    from desk.report_html import build_html
    closes = pd.DataFrame({"UMC": [24.0, 24.07], "DELL": [580.0, 586.94]}, index=pd.to_datetime(["2026-09-16", "2026-09-17"]))
    ctx = _ctx(news=[{"symbol": "UMC", "headline": "chip demand", "age_h": 5.0, "source": "x", "flags": []}])
    ctx["holdings"] = holdings_at_close(ctx["positions"], closes, ctx["cash"])
    ctx["quote_links"] = {s: f"https://www.google.com/finance/quote/{s}:{e}" for s, e in
                          [("UMC", "NYSE"), ("DELL", "NYSE"), ("HUM", "NYSE"), ("AMD", "NASDAQ"), ("SPY", "NYSEARCA")]}
    text, html = build_report(ctx), build_html(ctx)
    assert "CURRENT HOLDINGS (as of close 2026-09-17)" in text and "UMC" in text.split("CURRENT HOLDINGS")[1]
    assert "invested $" in text and "+ cash $" in text
    assert "Current holdings · as of close 2026-09-17" in html and "&amp;middot;" not in html
    def section(title):   # a section runs from its title to the next section title
        return html.split(title, 1)[1].split("letter-spacing:.09em", 1)[0]
    for sym, title in [("UMC", "Current holdings"), ("HUM", "Results today"), ("AMD", "Working for the next open"),
                       ("UMC", "Notable news"), ("UMC", "Notable moves")]:
        assert f'href="https://www.google.com/finance/quote/{sym}:' in section(title), (sym, title)
    assert 'href="https://www.google.com/finance/quote/SPY:NYSEARCA"' in html.split("Performance vs SPY")[1][:3000]
    # A ticker with no verified exchange stays plain bold text.
    assert "<b>TXG</b>" in html


def test_the_email_waits_for_a_slow_desk_run_then_says_so():
    """Desk at 13:45, email at 14:00, desk p95 ~5 minutes: a slow run used to leave the email reading a
    missing brief with nothing to say so (monitor F-15, 2026-09-25)."""
    from datetime import date
    import report_daily as rd
    t = {"now": 0.0}
    clock, sleep = (lambda: t["now"]), (lambda s: t.__setitem__("now", t["now"] + s))
    seq = iter(["running", "running", "done"])
    assert rd.wait_for_desk(date(2026, 9, 25), True, clock=clock, sleep=sleep, status=lambda d: next(seq)) is None
    assert t["now"] == 60                                             # two polls, then done
    t["now"] = 0.0
    msg = rd.wait_for_desk(date(2026, 9, 25), True, minutes=1, clock=clock, sleep=sleep, status=lambda d: "running")
    assert msg and "still running" in msg and "launchd.log" in msg
    assert rd.wait_for_desk(date(2026, 9, 26), False, status=lambda d: "missing") is None     # holiday: no wait


def test_desk_status_reads_the_brief_and_unfinished_runs(tmp_path):
    from datetime import date
    import report_daily as rd
    from desk import telemetry as T
    today = date.today()
    assert rd.desk_status(today, tmp_path) == "missing"
    T.start_run("desk")
    assert rd.desk_status(today, tmp_path) == "running"
    (tmp_path / f"{today.isoformat()}.md").write_text("DESK BRIEF")
    T.end_run("ok")
    assert rd.desk_status(today, tmp_path) == "done"


def test_a_sent_email_leaves_a_marker_and_a_failed_one_does_not(tmp_path, monkeypatch):
    """The marker is how the 14:00 job and a late desk run's follow-up know the day's email went out."""
    from datetime import date
    import report_daily as rd
    monkeypatch.setattr(rd, "STATE_DIR", tmp_path)
    today = date(2026, 9, 29)
    monkeypatch.setattr(rd, "send_email", lambda *a, **k: "SMTP FAILED (SMTPServerDisconnected): x")
    rd.deliver(today, "s", "text", "<p>", {}, {})
    assert not rd.sent_marker(today).exists()                     # a failed send must be retried
    monkeypatch.setattr(rd, "send_email", lambda *a, **k: "emailed mark via smtp")
    rd.deliver(today, "s", "text", "<p>", {}, {})
    assert rd.sent_marker(today).read_text().startswith("emailed mark via smtp at ")
