"""Monitor 2026-12-04 findings F-74 / F-75 (R-80, R-81)."""
from desk import parity
from desk.analyst import prompt_composition


def test_every_fact_field_a_symbol_carries_is_counted_however_small():
    big = {"headlines": ["x" * 400] * 3}
    small = {f"pad{i}": "y" * 50 for i in range(10)}
    payload = {"holdings": [{"symbol": "BRZE", "facts": {**big, **small, "merger_filings": ["DEFM14A 2026-11-30"]}}],
               "candidates": [{"symbol": "VRNS", "facts": {**big, "merger_filings": ["PREM14A 2026-11-20"],
                                                           "offering_filings": []}}]}
    comp = prompt_composition(payload)
    assert "merger_filings" not in comp["prompt_fact_fields"]          # too small for the top 8 by size
    assert comp["prompt_fact_field_symbols"]["merger_filings"] == 2    # but counted here
    assert "offering_filings" not in comp["prompt_fact_field_symbols"]  # empty is not carried


def test_parity_names_the_merger_gate_and_the_rules_it_skips():
    assert parity.gate_class("blocked: pending merger: DEFM14A 2026-11-30") == "merger"
    assert parity.gate_class("blocked: earnings in 3d") == "earnings"
    assert parity.gate_class("blocked: earnings date lookup failed - not bought blind") == "unsimulated"
    assert parity.gate_class("analyst_remove: pending acquisition") == "unsimulated"
    cfg = {"analyst": {"enabled": True}, "facts": {"enabled": True, "offering_block": False, "merger_block": True}}
    rules = parity.live_rules_not_replayed(cfg)
    assert "facts.merger_block" in rules and "analyst" in rules and "facts.offering_block" not in rules
    cfg["facts"]["merger_block"] = False
    assert "facts.merger_block" not in parity.live_rules_not_replayed(cfg)
    a = {k: 0.0 for k in ("matched_difference", "matched_live", "matched_backtest", "backtest_only_other",
                          "live_only", "residual", "backtest_only_gated_retired", "backtest_only_gated_earnings",
                          "backtest_only_gated_unsimulated")}
    a.update(backtest_only_gated_merger=0.4, backtest_only_gated=0.4)
    md = "\n".join(parity.markdown({"window": "a", "live_return": 0, "backtest_return": 0, "spy_return": 0,
                                    "equity_gap_pts": 0.0, "live_cash_share": 0.1, "backtest_cash_share": 0.1,
                                    "attribution_pts": a, "live_rules_not_replayed": ["analyst", "facts.merger_block"],
                                    "entries": {"both": 0, "backtest_only": 1, "live_only": 0, "overlap": 0,
                                                "backtest_only_gated_live": 1, "backtest_only_names": [],
                                                "live_only_names": []}}))
    assert "pending merger (not simulated) -0.4" in md
    assert "live rules the replay does not apply: analyst, facts.merger_block" in md
