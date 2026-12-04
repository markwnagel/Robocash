"""A pending acquisition blocks a candidate after its headline has aged out (BRZE, bought 2026-12-01)."""
from datetime import date

from desk.analyst import analyst_rules
from desk.config import load_config
from desk.edgar import merger_filings
from desk.facts import candidate_blockers

BRZE = [{"form": "DEFM14A", "date": date(2026, 11, 30)}, {"form": "PREM14A", "date": date(2026, 11, 20)},
        {"form": "DEFA14A", "date": date(2026, 11, 10)}, {"form": "8-K", "date": date(2026, 10, 20)}]
VTRS = [{"form": "SC TO-T", "date": date(2026, 10, 30)}]          # the bidder's form: VTRS is buying, not sold
TENDER = [{"form": "SCHEDULE 14D9", "date": date(2026, 9, 1)}]
OLD = [{"form": "DEFM14A", "date": date(2025, 6, 1)}]


def test_target_side_filings_are_found_newest_first():
    today = date(2026, 12, 3)
    assert merger_filings(BRZE, today) == ["DEFM14A 2026-11-30", "PREM14A 2026-11-20"]
    assert merger_filings(TENDER, today) == ["SCHEDULE 14D9 2026-09-01"]
    assert merger_filings(VTRS, today) == []
    assert merger_filings(OLD, today) == []                       # older than a year
    assert merger_filings(OLD, today, days=600) == ["DEFM14A 2025-06-01"]


def test_a_pending_merger_blocks_a_candidate_unless_switched_off():
    fcfg = {**load_config()["facts"]}
    f = {"merger_filings": ["DEFM14A 2026-11-30", "PREM14A 2026-11-20"]}
    assert candidate_blockers(f, fcfg) == ["pending merger: DEFM14A 2026-11-30; PREM14A 2026-11-20"]
    assert candidate_blockers(f, {**fcfg, "merger_block": False}) == []
    assert candidate_blockers({"merger_filings": []}, fcfg) == []


def test_the_analyst_is_told_what_the_field_means():
    r = analyst_rules(load_config())["merger_filings"]
    assert "not a data error" in r and "pending acquisition" in r
