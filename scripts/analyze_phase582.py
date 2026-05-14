"""
Phase 5.8.2 Verdict + Comparison to 5.7.5 and 5.8.1.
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
    print(f"{'cell':>6}  {'trades':>8}  {'sharpe':>10}  {'winrate':>8}")
    print("-" * 50)
    for _, r in df.iterrows():
        print(f"  s{r['seed']} f{r['fold_id']}  {r['n_trades']:>8}  "
              f"{r['sharpe']:>+10.3f}  {r['win_rate']:>7.1f}%")


def panel_summary(df, label):
    fdf = df[df["n_trades"] >= MIN_TRADES]
    print(f"\n--- {label} filtered (>= {MIN_TRADES} trades) ---")
    print(f"  N cells:        {len(fdf)} of {len(df)}")
    if len(fdf) < 2:
        return fdf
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
    print(f"  Cells >0:       {(fdf['sharpe'] > 0).sum()} of {len(fdf)}")
    return fdf


def headtohead(dfs, labels):
    print(f"\n{'='*80}")
    print(f"  THREE-WAY COMPARISON")
    print(f"{'='*80}")
    print(f"\n{'metric':<28}", end="")
    for lab in labels:
        print(f" {lab:>11}", end="")
    print()
    print("-" * (28 + 12 * len(labels)))
    rows = [
        ("Cells trading (>=200)", lambda d: int((d['n_trades'] >= MIN_TRADES).sum())),
        ("Mean trades/cell",      lambda d: f"{d['n_trades'].mean():.0f}"),
        ("Mean Sharpe (all)",     lambda d: f"{d['sharpe'].mean():+.3f}"),
        ("Std Sharpe (all)",      lambda d: f"{d['sharpe'].std(ddof=1):.3f}"),
        ("Median Sharpe (all)",   lambda d: f"{d['sharpe'].median():+.3f}"),
        ("Cells positive (all)",  lambda d: int((d['sharpe'] > 0).sum())),
        ("Mean win rate",         lambda d: f"{d['win_rate'].mean():.1f}%"),
    ]
    for label, fn in rows:
        print(f"{label:<28}", end="")
        for df in dfs:
            print(f" {fn(df):>11}", end="")
        print()


def main():
    P575 = PROJECT_ROOT / "results" / "phase5_7_5" / "phase575.db"
    P581 = PROJECT_ROOT / "results" / "phase5_8_1" / "phase581.db"
    P582 = PROJECT_ROOT / "results" / "phase5_8_2" / "phase582.db"

    p575 = collect(P575, "phase5_7_5_pressure")
    p581 = collect(P581, "phase5_8_1_framestack")
    p582 = collect(P582, "phase5_8_2_bigger_mlp")

    print_per_cell(p575, "5.7.5 (no stack, MLP[64,64])")
    print_per_cell(p581, "5.8.1 (stack=8, MLP[64,64])")
    print_per_cell(p582, "5.8.2 (stack=8, MLP[256,256,256])")

    panel_summary(p575, "5.7.5")
    panel_summary(p581, "5.8.1")
    panel_summary(p582, "5.8.2")

    headtohead([p575, p581, p582], ["5.7.5", "5.8.1", "5.8.2"])

    print(f"\n{'='*80}")
    print(f"  PHASE 5.8.2 VERDICT")
    print(f"{'='*80}")
    std_575 = p575['sharpe'].std(ddof=1)
    std_582 = p582['sharpe'].std(ddof=1)
    wr_575 = p575['win_rate'].mean()
    wr_582 = p582['win_rate'].mean()

    print(f"\n  Seed variance: 5.7.5={std_575:.3f} -> 5.8.2={std_582:.3f}  "
          f"({(std_582-std_575)/std_575*100:+.1f}%)")
    print(f"  Win rate:      5.7.5={wr_575:.1f}% -> 5.8.2={wr_582:.1f}%  "
          f"({wr_582-wr_575:+.1f}pp)")

    print(f"\n  INTERPRETATION:")
    if wr_582 > 52 and std_582 > std_575:
        print(f"    Win rate IMPROVED (>52%) but variance GREW.")
        print(f"    The bigger MLP is producing SOME real signal, but it's")
        print(f"    not consistent across seeds. This is the classic 'high-capacity")
        print(f"    network finds different solutions per seed' pattern.")
        print(f"\n  RECOMMENDATION:")
        print(f"    Move to Phase 5.8.3 (LSTM) - recurrent networks typically have")
        print(f"    BOTH higher capacity AND lower seed variance than MLPs.")
    elif std_582 < std_575 * 0.75:
        print(f"    Variance DROPPED materially. Bigger MLP solves it.")
        print(f"\n  RECOMMENDATION: Lock this architecture, move to Phase 5.9 (reward design).")
    else:
        print(f"    Mixed signal. See per-cell breakdown.")


if __name__ == "__main__":
    main()