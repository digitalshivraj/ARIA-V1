"""
Phase 5.8.1 - Frame Stacking Verdict + Head-to-Head vs Phase 5.7.5.

Reuses Phase 5.5 statistical machinery, filtered by >=200 trades.
Compares seed-variance behavior across the two experiments.
"""
import sys
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from aria.diagnostics.statistics import (
    fetch_trade_pnls, fetch_bar_returns,
    bootstrap_sharpe_ci, sharpe_significance,
)

MIN_TRADES = 200


def collect(db_path, experiment_id):
    with sqlite3.connect(str(db_path)) as conn:
        cells = conn.execute(
            "SELECT reward_fn, seed, fold_id, run_id "
            "FROM cells WHERE experiment_id=? AND status='ok' "
            "ORDER BY seed, fold_id",
            (experiment_id,)
        ).fetchall()
    records = []
    for reward_fn, seed, fold_id, run_id in cells:
        rets = fetch_bar_returns(db_path, run_id)
        pnls = fetch_trade_pnls(db_path, run_id)
        ss = sharpe_significance(rets, agent_name=run_id, n_boot=2000)
        records.append({
            "seed": seed, "fold_id": fold_id,
            "n_trades": int(pnls.size),
            "sharpe": ss.sharpe,
            "sharpe_p_lo": ss.p_value_lo,
            "win_rate": float((pnls > 0).mean() * 100) if pnls.size else 0.0,
        })
    return pd.DataFrame(records)


def print_per_cell(df, label):
    print(f"\n{'='*80}")
    print(f"  {label} - PER CELL")
    print(f"{'='*80}")
    print(f"{'cell':>8}  {'trades':>8}  {'sharpe':>10}  {'p_lo':>8}  {'winrate':>8}")
    print("-" * 70)
    for _, r in df.iterrows():
        print(f"  s{r['seed']} f{r['fold_id']}  {r['n_trades']:>8}  "
              f"{r['sharpe']:>+10.3f}  {r['sharpe_p_lo']:>8.4f}  "
              f"{r['win_rate']:>7.1f}%")


def filter_summary(df, label):
    fdf = df[df["n_trades"] >= MIN_TRADES]
    print(f"\n--- {label} filtered (>= {MIN_TRADES} trades) ---")
    print(f"  N cells:        {len(fdf)} of {len(df)}")
    if len(fdf) < 2:
        print(f"  Cannot compute CI - too few surviving cells")
        return fdf, None, None

    rng = np.random.default_rng(42)
    sharpes = fdf["sharpe"].values
    idx = rng.integers(0, len(sharpes), size=(5000, len(sharpes)))
    boots = sharpes[idx].mean(axis=1)
    ci_lo = float(np.quantile(boots, 0.025))
    ci_hi = float(np.quantile(boots, 0.975))

    print(f"  Mean Sharpe:    {fdf['sharpe'].mean():+.3f}")
    print(f"  Median Sharpe:  {fdf['sharpe'].median():+.3f}")
    print(f"  Std Sharpe:     {fdf['sharpe'].std(ddof=1):.3f}")
    print(f"  95% CI panel:   [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"  Mean trades:    {fdf['n_trades'].mean():.0f}")
    print(f"  Mean winrate:   {fdf['win_rate'].mean():.1f}%")
    return fdf, ci_lo, ci_hi


def headtohead(p575, p581):
    print(f"\n{'='*80}")
    print(f"  HEAD-TO-HEAD: 5.7.5 (no stack) vs 5.8.1 (n_stack=8)")
    print(f"{'='*80}")
    print(f"\n{'metric':<22} {'5.7.5':>12} {'5.8.1':>12} {'delta':>12}")
    print("-" * 65)
    for label, fn in [
        ("Cells trading (>=200)", lambda d: (d['n_trades'] >= MIN_TRADES).sum()),
        ("Mean trades/cell",      lambda d: d['n_trades'].mean()),
        ("Mean Sharpe (all)",     lambda d: d['sharpe'].mean()),
        ("Std Sharpe (all)",      lambda d: d['sharpe'].std(ddof=1)),
        ("Median Sharpe (all)",   lambda d: d['sharpe'].median()),
        ("Mean win rate",         lambda d: d['win_rate'].mean()),
    ]:
        v575 = fn(p575)
        v581 = fn(p581)
        delta = v581 - v575
        sign = "" if delta == 0 else ("+" if delta > 0 else "")
        print(f"{label:<22} {v575:>12.3f} {v581:>12.3f} {sign}{delta:>11.3f}")


def verdict(p575_fdf, p575_lo, p581_fdf, p581_lo, p575, p581):
    print(f"\n{'='*80}")
    print(f"  PHASE 5.8.1 VERDICT")
    print(f"{'='*80}")

    # Did seed variance decrease?
    std_575 = p575['sharpe'].std(ddof=1)
    std_581 = p581['sharpe'].std(ddof=1)
    var_change = (std_581 - std_575) / std_575 * 100

    print(f"\n  Primary hypothesis test:")
    print(f"    Std Sharpe 5.7.5: {std_575:.3f}")
    print(f"    Std Sharpe 5.8.1: {std_581:.3f}")
    print(f"    Change:           {var_change:+.1f}%")
    if std_581 < std_575 * 0.75:
        print(f"    -> Variance materially reduced. Frame stacking helped.")
    elif std_581 < std_575:
        print(f"    -> Variance slightly reduced. Not decisive.")
    else:
        print(f"    -> Variance UNCHANGED OR WORSE. Frame stacking did not solve seed sensitivity.")

    # Did mean improve?
    print(f"\n  Secondary check (mean Sharpe):")
    print(f"    5.7.5: {p575['sharpe'].mean():+.3f}")
    print(f"    5.8.1: {p581['sharpe'].mean():+.3f}")

    # Trade count regression
    print(f"\n  Trade count regression:")
    print(f"    5.7.5 mean trades: {p575['n_trades'].mean():.0f}")
    print(f"    5.8.1 mean trades: {p581['n_trades'].mean():.0f}")
    if p581['n_trades'].mean() < p575['n_trades'].mean() * 0.5:
        print(f"    -> Frame stacking CUT trading activity by >50%. Possible regression.")

    print(f"\n  RECOMMENDATION:")
    if std_581 < std_575 * 0.75 and p581['sharpe'].mean() >= p575['sharpe'].mean() - 0.2:
        print(f"    Frame stacking helps. Move to Phase 5.8.2 (bigger MLP) on this base.")
    elif std_581 >= std_575 and p581['sharpe'].mean() < p575['sharpe'].mean():
        print(f"    Frame stacking did not help. Skip Phase 5.8.2 (bigger MLP).")
        print(f"    Go directly to Phase 5.8.3 (LSTM/RecurrentPPO) - temporal context")
        print(f"    needs a real recurrent architecture, not a flat memory window.")
    else:
        print(f"    Mixed signal. Inspect per-cell results before deciding next step.")


def main():
    P575_DB = PROJECT_ROOT / "results" / "phase5_7_5" / "phase575.db"
    P581_DB = PROJECT_ROOT / "results" / "phase5_8_1" / "phase581.db"

    print("Collecting Phase 5.7.5 (no stacking)...")
    p575 = collect(P575_DB, "phase5_7_5_pressure")
    print("Collecting Phase 5.8.1 (n_stack=8)...")
    p581 = collect(P581_DB, "phase5_8_1_framestack")

    print_per_cell(p575, "PHASE 5.7.5 (no stacking)")
    print_per_cell(p581, "PHASE 5.8.1 (n_stack=8)")

    p575_fdf, lo575, hi575 = filter_summary(p575, "5.7.5")
    p581_fdf, lo581, hi581 = filter_summary(p581, "5.8.1")

    headtohead(p575, p581)
    verdict(p575_fdf, lo575, p581_fdf, lo581, p575, p581)


if __name__ == "__main__":
    main()