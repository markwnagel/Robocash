"""regime.off_band_pct: hysteresis on the SPY/MA half of the regime gate (weekly audit 2026-12-05)."""
import pandas as pd
from desk.regime import current_regime, regime_state_series, trend_off

IDX = pd.date_range("2026-01-01", periods=8)
SPY = pd.Series([100, 99.5, 97, 99, 101, 99.5, 97.9, 100], index=IDX, dtype=float)
MA = pd.Series(100.0, index=IDX)


def test_no_band_is_the_plain_crossing():
    assert list(trend_off(SPY, MA, 0)) == [False, True, True, True, False, True, True, False]


def test_a_band_goes_off_only_below_it_and_back_on_only_at_the_ma():
    # 99.5 is inside the band: stays on. 97 is below it: off, and 99 keeps it off. 101 clears the MA: on again.
    assert list(trend_off(SPY, MA, 0.02)) == [False, False, True, True, False, False, True, False]


def test_the_band_reaches_the_state_and_vix_still_overrides_it():
    spy = pd.Series([100.0] * 200 + [99.0] * 5, index=pd.bdate_range("2025-01-01", periods=205))
    rcfg = {"spy_ma_days": 200, "vix_risk_off": 30, "risk_off_scale": 0.5}
    assert regime_state_series(spy, None, rcfg).iloc[-1] == "off"                      # plain: 99 < MA
    assert regime_state_series(spy, None, {**rcfg, "off_band_pct": 0.02}).iloc[-1] == "neutral"
    vix = pd.Series(35.0, index=spy.index)
    assert current_regime(spy, vix, {**rcfg, "off_band_pct": 0.02})["state"] == "off"


def test_the_band_is_off_by_default_and_validated():
    from desk.config import load_config, validate
    cfg = load_config()
    assert cfg["regime"]["off_band_pct"] == 0
    import pytest
    with pytest.raises(ValueError, match="off_band_pct"):
        validate({**cfg, "regime": {**cfg["regime"], "off_band_pct": 2}})
