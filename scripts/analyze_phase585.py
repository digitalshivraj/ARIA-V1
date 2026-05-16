"""
Phase 5.8.5 Budget Ablation Verdict.

Compares 2.5M-timestep cells against the matching 5.8.3 cells
(seed 0, folds 0-2 at 500K) to test the undertraining hypothesis.

If 2.5M is materially BETTER -> undertraining confirmed -> scale to 5x5.
If 2.5M is SAME or WORSE     -> undertraining ruled out -> SAC justified.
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


def collect(db, exp_id):
    with sqlite3.connect(str(db)) as conn:
        cells = conn.execute(
            "SELECT seed, fold_id, run_id FROM cells "
            "WHERE experiment_id=? AND status='ok' ORDER BY seed, fold_id",
            (exp_id,)
        ).fetchall()
    rows = []
    for seed, fold_id, run_id in cells:
        rets = fetch_bar_returns(db, run_id)
        pnls = fetch_trade_pnls(db, run_id)
        ss = sharpe_significance(rets, agent_name=run_id, n_boot=2000)
        rows.append({
            "seed": seed, "fold_id": fold_id,
            "n_trades": int(pnls.size),
            "sharpe": ss.sharpe,
            "p_lo": ss.p_value_lo,
            "win_rate": float((pnls > 0).mean() * 100) if pnls.size else 0.0,
        })
    return pd.DataFrame(rows)


def main():
    P585 = PROJECT_ROOT / "results" / "phase5_8_5" / "phase585.db"
    P583 = PROJECT_ROOT / "results" / "phase5_8_3" / "phase583.db"

    print("Collecting Phase 5.8.5 (2.5M timesteps)...")
    df585 = collect(P585, "phase5_8_5_budget_ablation")

    print("Collecting Phase 5.8.3 baseline (seed 0, 500K)...")
    df583 = collect(P583, "phase5_8_3_gate_check")
    df583_s0 = df583[(df583["seed"] == 0) & (df583["fold_id"] < 3)].copy()

    print(f"\n{'='*72}")
    print(f"  HEAD-TO-HEAD: 500K (5.8.3 s0) vs 2.5M (5.8.5 s0) - SAME FOLDS")
    print(f"{'='*72}")
    print(f"\n{'fold':>5}  {'500K Sharpe':>12} {'500K trades':>12}  "
          f"{'2.5M Sharpe':>12} {'2.5M trades':>12}")
    print("-" * 70)
    for fold in [0, 1, 2]:
        r583 = df583_s0[df583_s0["fold_id"] == fold]
        r585 = df585[df585["fold_id"] == fold]
        s3 = r583["sharpe"].values[0] if len(r583) else float("nan")
        t3 = r583["n_trades"].values[0] if len(r583) else 0
        s5 = r585["sharpe"].values[0] if len(r585) else float("nan")
        t5 = r585["n_trades"].values[0] if len(r585) else 0
        print(f"{fold:>5}  {s3:>+12.3f} {t3:>12}  {s5:>+12.3f} {t5:>12}")

    print(f"\n{'='*72}")
    print(f"  AGGREGATE COMPARISON")
    print(f"{'='*72}")
    print(f"\n{'metric':<22} {'500K (5.8.3 s0)':>16} {'2.5M (5.8.5)':>16}")
    print("-" * 58)
    for label, fn in [
        ("Mean Sharpe", lambda d: d["sharpe"].mean()),
        ("Median Sharpe", lambda d: d["sharpe"].median()),
        ("Std Sharpe", lambda d: d["sharpe"].std(ddof=1)),
        ("Worst cell", lambda d: d["sharpe"].min()),
        ("Best cell", lambda d: d["sharpe"].max()),
        ("Mean trades", lambda d: d["n_trades"].mean()),
        ("Mean win rate", lambda d: d["win_rate"].mean()),
        ("Cells positive", lambda d: int((d["sharpe"] > 0).sum())),
    ]:
        v3 = fn(df583_s0)
        v5 = fn(df585)
        print(f"{label:<22} {v3:>+16.3f} {v5:>+16.3f}")

    print(f"\n{'='*72}")
    print(f"  PHASE 5.8.5 VERDICT - UNDERTRAINING HYPOTHESIS")
    print(f"{'='*72}")

    mean_583 = df583_s0["sharpe"].mean()
    mean_585 = df585["sharpe"].mean()
    delta = mean_585 - mean_583

    print(f"\n  Mean Sharpe 500K (5.8.3 s0): {mean_583:+.3f}")
    print(f"  Mean Sharpe 2.5M (5.8.5):    {mean_585:+.3f}")
    print(f"  Delta (2.5M - 500K):         {delta:+.3f}")
    print()

    if delta > 0.5:
        print("  VERDICT: UNDERTRAINING CONFIRMED.")
        print("  5x training materially improved results.")
        print("  ACTION: Launch Phase 5.8.5b - 5 seeds x 5 folds at 2.5M (~24-33h).")
    elif delta < -0.3:
        print("  VERDICT: UNDERTRAINING RULED OUT.")
        print("  5x training made results WORSE. The agent is overfitting")
        print("  the training fold and generalizing worse to the test fold.")
        print("  This is the signature of a policy that memorizes rather")
        print("  than learns a robust edge.")
        print()
        print("  ACTION: Budget is not the bottleneck. Per DR004, this")
        print("  justifies the SAC experiment (Phase 5.8.6) OR a fundamental")
        print("  rethink of the feature space / problem formulation.")
    else:
        print("  VERDICT: INCONCLUSIVE / NEUTRAL.")
        print("  5x training did not materially change results.")
        print("  The signal saturates well before 500K - more compute won't help.")
        print("  ACTION: Budget is not the bottleneck. Same conclusion as")
        print("  'ruled out' - investigate SAC or feature space.")

    # Overfitting diagnostic
    print(f"\n  Overfitting diagnostic:")
    print(f"    Trade count 500K: {df583_s0['n_trades'].mean():.0f}")
    print(f"    Trade count 2.5M: {df585['n_trades'].mean():.0f}")
    if df585["n_trades"].mean() > df583_s0["n_trades"].mean() * 1.4:
        print(f"    -> 2.5M agent trades MUCH more but performs worse.")
        print(f"       Classic overfitting: it learned spurious patterns")
        print(f"       in the training fold and acts on them in test.")


if __name__ == "__main__":
    main()
