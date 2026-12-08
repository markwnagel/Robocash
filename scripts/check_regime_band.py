#!/usr/bin/env python
"""Point-in-time check of a hysteresis band on the regime gate (regime.off_band_pct; weekly audit 2026-12-05).

SPY crossed its 200-day MA three times in seven sessions in Nov-Dec 2026, flipping target positions 10/20/10 and
freezing entries. A band goes risk-off only below MA x (1 - band) and back on only at the MA (desk/regime.trend_off).

Pre-registered before any result was seen (the audit's bar, one run per variant, no tuning after the fact):
  today   0     a plain crossing (config as it is)
  band02  0.02
  band03  0.03  run so a 0.02 result is not a single lucky point
  band05  0.05
12 starts a month apart in each window (2018-26 and 2023-26), point-in-time universe with delistings. The bar is
judged on the 4 quarterly starts (offsets 0/3/6/9), as in every earlier study; all 12 are reported as a check:
  median six-month excess vs SPY better in >= 3/4 starts in BOTH windows,
  p10 of six-month excess no worse in >= 3/4 starts in both windows,
  median max drawdown no worse in either window,
  and not exposure: an excess gain under ~1pt alongside higher invested % and a deeper drawdown is rejected.
Each variant is logged to trials.jsonl.

  python scripts/check_regime_band.py [--capital 100000]
"""
import argparse, json, os, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.chdir(Path(__file__).resolve().parent.parent)
import backtest as B, robustness as R
from desk import pit
from desk.config import load_config
from desk.regime import regime_state_series

WINDOWS = {"full": "2018-01-02", "recent": "2023-09-11"}
END = "2026-09-11"
VARIANTS = (("today", 0.0), ("band02", 0.02), ("band03", 0.03), ("band05", 0.05))
QUARTERLY = (0, 3, 6, 9)


def flips(spy, vix, rcfg, start, end) -> int:
    """How often the regime state changed inside the run's window: the whipsaw the band is meant to cut."""
    st = regime_state_series(spy, vix, rcfg)
    st = st[(st.index >= pd.Timestamp(start)) & (st.index <= pd.Timestamp(end))]
    return int((st != st.shift()).iloc[1:].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float)
    args = ap.parse_args()
    cfg = load_config()
    assert cfg["account"]["paper"] is True
    capital = args.capital or float(cfg["account"]["starting_capital"])
    root = Path(cfg["_root"]); hist = root / "state" / "history"
    build = json.loads((hist / "pit" / "build.json").read_text())
    panel_path = root / build["prices"]
    panel = pd.read_pickle(panel_path); dates = panel["close"].index
    members_pit = pit.expand(pd.read_csv(hist / "pit" / "members.csv"), dates)
    from alpaca.data.historical import StockHistoricalDataClient
    from desk.config import alpaca_keys
    from desk.regime import vix_series
    spy = B.frozen_prices(StockHistoricalDataClient(*alpaca_keys()), ["SPY"], 2750, cfg, pd.Timestamp(END))[0]["close"]["SPY"].dropna()
    vix = vix_series(root / cfg["data"]["cache_dir"])
    earnings = pd.read_csv(hist / "earnings.csv") if (hist / "earnings.csv").exists() else None
    out = root / "state" / "robustness" / f"2026-12-08-regime-band-{int(capital)}"; out.mkdir(parents=True, exist_ok=True)
    inputs = out / "_inputs.pkl"
    pd.to_pickle({"cfg": cfg, "spy": spy, "vix": vix, "earnings": earnings, "capital": capital,
                  "members": {"pit": members_pit}}, inputs)
    jobs = []
    for wname, ws in WINDOWS.items():
        for k in range(12):
            st = str((pd.Timestamp(ws) + pd.DateOffset(months=k)).date())
            for v, band in VARIANTS:
                jobs.append({"name": f"{v}|{wname}@{k}", "group": wname, "start": st, "end": END, "variant": v,
                             "offset": k, "overrides": [(("regime", "off_band_pct"), band)]})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(24, (os.cpu_count() or 2) - 2)),
                             initializer=R._init, initargs=(str(inputs), str(panel_path))) as ex:
        res = {r["name"]: r for r in ex.map(R.run_job, jobs, chunksize=1)}
    inputs.unlink(missing_ok=True)
    R.log_variant_trials(root / "state" / "history" / "trials.jsonl", jobs, res, f"regime-band-2026-12-08-{int(capital)}")
    rows = []
    for j in jobs:
        r = res[j["name"]]; st = R.full_stats(r["equity"])
        years = max((r["equity"].index[-1] - r["equity"].index[0]).days / 365.25, 1e-9)
        rows.append({"variant": j["variant"], "window": j["group"], "offset": j["offset"], "start": j["start"],
                     "n_trades": r["n_trades"], "trades_yr": r["n_trades"] / years, "cagr": st["cagr"],
                     "maxdd": st["maxdd"], "sharpe": st["sharpe"], **R.excess_vs_spy(r["equity"], spy),
                     "invested": float(1 - (r["cash"] / r["equity"]).mean()),
                     "flips": flips(spy, vix, {**cfg["regime"], "off_band_pct": dict(VARIANTS)[j["variant"]]},
                                    j["start"], END)})
    df = pd.DataFrame(rows); df.to_csv(out / "runs.csv", index=False)
    print(f"{len(jobs)} runs at ${capital:,.0f} in {time.time() - t0:.0f}s -> {out}")
    for label, offs in (("4 quarterly starts (the bar)", QUARTERLY), ("12 monthly starts (check)", tuple(range(12)))):
        print(f"\n== {label}")
        sub = df[df.offset.isin(offs)]
        n = len(offs)
        for w, g in sub.groupby("window", sort=False):
            base = g[g.variant == "today"].set_index("offset")
            for v, _ in VARIANTS:
                x = g[g.variant == v].set_index("offset")
                print(f"{w:6} {v:7} 6m vs SPY {x.excess_6m_median.median():+6.2%} "
                      f"(better {int((x.excess_6m_median > base.excess_6m_median).sum())}/{n})  "
                      f"p10 {x.excess_6m_p10.median():+6.2%} (no worse {int((x.excess_6m_p10 >= base.excess_6m_p10).sum())}/{n})  "
                      f"CAGR {x.cagr.median():6.2%} (better {int((x.cagr > base.cagr).sum())}/{n})  "
                      f"max DD {x.maxdd.median():6.1%} (no worse {int((x.maxdd >= base.maxdd).sum())}/{n})  "
                      f"invested {x.invested.median():4.0%}  trades/yr {x.trades_yr.median():4.0f}  flips {x.flips.median():.0f}")


if __name__ == "__main__":
    main()
