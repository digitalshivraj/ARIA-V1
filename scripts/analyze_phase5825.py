"""
Phase 5.8.2.5 Verdict + Comparison to 5.7.5, 5.8.1, 5.8.2.

Key questions:
  1. Did MAE penalty prevent the -6.25 Sharpe blowup?
  2. Did seed variance reduce?
  3. Filtered Sharpe CI - does it now exclude zero?
"""
import sys
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from aria.diagnostics.statistics import (
    fetch_trade_pnls, fetch_bar_returns, sharpe_significance,
)

MIN_TRADES = 200


def collect(db_path, experiment_id):
    with sqlite3.connect(str(db_path)) as conn:
        cells = conn.execute(
            "SELECT seed, fold_id, run_id FROM cells "
            "WHERE experiment_id=? AND status='ok' ORDER BY seed, fold_id",
            (experiment_id,)
        ).fetchall()
    records = []
    for seed, fold_id, run_id in cells:
        rets = fetch_bar_returns(db_path, run_id)
        pnls = fetch_trade_pnls(db_path, run_id)
        ss = sharpe_significance(rets, agent_name=run_id, n_boot=2000)
        records.append({
            "seed": seed, "fold_id": fold_id,
            "n_trades": int(pnls.size),
            "sharpe": ss.sharpe,
            "p_lo": ss.p_value_lo,
            "win_rate": float((pnls > 0).mean() * 100) if pnls.size else 0.0,
        })
    return pd.DataFrame(records)


def print_per_cell(df, label):
    print(f"\n{'='*70}")
    print(f"  {label} - PER CELL")
    print(f"{'='*70}")
    print(f"{'cell':>6}  {'trades':>8}  {'sharpe':>10}  {'p_lo':>8}  {'winrate':>8}")
    print("-" * 60)
    for _, r in df.iterrows():
        print(f"  s{r['seed']} f{r['fold_id']}  {r['n_trades']:>8}  "
              f"{r['sharpe']:>+10.3f}  {r['p_lo']:>8.4f}  "
              f"{r['win_rate']:>7.1f}%")


def panel_summary(df, label):
    fdf = df[df["n_trades"] >= MIN_TRADES]
    print(f"\n--- {label} filtered (>= {MIN_TRADES} trades) ---")
    print(f"  N cells:        {len(fdf)} of {len(df)}")
    if len(fdf) < 2:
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
    print(f"  CI > 0:         {'YES' if ci_lo > 0 else 'no'}")
    print(f"  Min cell Sharpe: {fdf['sharpe'].min():+.3f}")
    print(f"  Mean trades:    {fdf['n_trades'].mean():.0f}")
    print(f"  Mean winrate:   {fdf['win_rate'].mean():.1f}%")
    print(f"  Cells >0:       {(fdf['sharpe'] > 0).sum()} of {len(fdf)}")
    return fdf, ci_lo, ci_hi


def headtohead(dfs, labels):
    print(f"\n{'='*85}")
    print(f"  FOUR-WAY COMPARISON")
    print(f"{'='*85}")
    print(f"\n{'metric':<26}", end="")
    for lab in labels:
        print(f" {lab:>11}", end="")
    print()
    print("-" * (26 + 12 * len(labels)))
    rows = [
        ("Cells trading (>=200)", lambda d: int((d['n_trades'] >= MIN_TRADES).sum())),
        ("Mean trades/cell",      lambda d: f"{d['n_trades'].mean():.0f}"),
        ("Mean Sharpe (all)",     lambda d: f"{d['sharpe'].mean():+.3f}"),
        ("Std Sharpe (all)",      lambda d: f"{d['sharpe'].std(ddof=1):.3f}"),
        ("Median Sharpe (all)",   lambda d: f"{d['sharpe'].median():+.3f}"),
        ("Min Sharpe (worst cell)", lambda d: f"{d['sharpe'].min():+.3f}"),
        ("Cells positive (all)",  lambda d: int((d['sharpe'] > 0).sum())),
        ("Mean win rate",         lambda d: f"{d['win_rate'].mean():.1f}%"),
    ]
    for label, fn in rows:
        print(f"{label:<26}", end="")
        for df in dfs:
            print(f" {fn(df):>11}", end="")
        print()


def verdict(p5825, p5825_ci):
    print(f"\n{'='*85}")
    print(f"  PHASE 5.8.2.5 VERDICT")
    print(f"{'='*85}")
    n_active = (p5825['n_trades'] >= MIN_TRADES).sum()
    worst = p5825['sharpe'].min()
    mean_all = p5825['sharpe'].mean()
    std_all = p5825['sharpe'].std(ddof=1)
    fdf, ci_lo, ci_hi = p5825_ci if p5825_ci else (None, None, None)

    print(f"\n  Decision criteria checklist:")
    print(f"    [{'X' if n_active >= 7 else ' '}] >= 7 of 9 cells trading (got {n_active})")
    print(f"    [{'X' if worst > -3.0 else ' '}] No cell below -3.0 Sharpe (worst: {worst:+.3f})")
    print(f"    [{'X' if mean_all > 0 else ' '}] Mean Sharpe > 0 (got {mean_all:+.3f})")
    if ci_lo is not None:
        print(f"    [{'X' if ci_lo > 0 else ' '}] Filtered Sharpe CI lower bound > 0 (got {ci_lo:+.3f})")
    print(f"    [{'X' if std_all < 2.0 else ' '}] Std Sharpe < 2.0 (got {std_all:.3f})")

    passing = sum([
        n_active >= 7,
        worst > -3.0,
        mean_all > 0,
        ci_lo > 0 if ci_lo is not None else False,
        std_all < 2.0,
    ])

    print(f"\n  Criteria passed: {passing} of 5")

    if passing >= 4:
        print(f"\n  STRONG SIGNAL - MAE penalty + bigger MLP + frame stacking")
        print(f"  shows the strongest result of any phase to date.")
        print(f"  RECOMMENDATION: Lock this configuration. Move to Phase 5.9 for")
        print(f"  reward tuning OR Phase 5.8.3 LSTM to see if it improves further.")
    elif passing >= 2:
        print(f"\n  PARTIAL SUCCESS - real progress over 5.8.2 but not gate-passing.")
        print(f"  RECOMMENDATION: Phase 5.8.3 LSTM is justified - recurrent network")
        print(f"  on this reward + features should push CI above zero.")
    else:
        print(f"\n  WEAK SIGNAL - MAE penalty did not materially help.")
        print(f"  RECOMMENDATION: Phase 5.8.3 LSTM as planned, MAE penalty kept.")


def main():
    P575 = PROJECT_ROOT / "results" / "phase5_7_5" / "phase575.db"
    P581 = PROJECT_ROOT / "results" / "phase5_8_1" / "phase581.db"
    P582 = PROJECT_ROOT / "results" / "phase5_8_2" / "phase582.db"
    P5825 = PROJECT_ROOT / "results" / "phase5_8_2_5" / "phase5825.db"

    p575 = collect(P575, "phase5_7_5_pressure")
    p581 = collect(P581, "phase5_8_1_framestack")
    p582 = collect(P582, "phase5_8_2_bigger_mlp")
    p5825 = collect(P5825, "phase5_8_2_5_mae_penalty")

    print_per_cell(p5825, "5.8.2.5 (MAE + pressure + stack=8 + MLP[256,256,256])")

    panel_summary(p575, "5.7.5")
    panel_summary(p581, "5.8.1")
    panel_summary(p582, "5.8.2")
    p5825_ci = panel_summary(p5825, "5.8.2.5")

    headtohead([p575, p581, p582, p5825], ["5.7.5", "5.8.1", "5.8.2", "5.8.2.5"])

    verdict(p5825, p5825_ci)


if __name__ == "__main__":
    main()