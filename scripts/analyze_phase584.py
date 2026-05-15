"""
Phase 5.8.4 LSTM Smoke Gate Verdict.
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
DB = PROJECT_ROOT / "results" / "phase5_8_4" / "phase584.db"
EXP = "phase5_8_4_lstm_smoke"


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
    df = collect(DB, EXP)

    print(f"\n{'='*70}")
    print(f"  PHASE 5.8.4 LSTM - PER CELL")
    print(f"{'='*70}")
    print(f"{'cell':>6}  {'trades':>8}  {'sharpe':>10}  {'p_lo':>8}  {'winrate':>8}")
    print("-" * 60)
    for _, r in df.iterrows():
        print(f"  s{r['seed']} f{r['fold_id']}  {r['n_trades']:>8}  "
              f"{r['sharpe']:>+10.3f}  {r['p_lo']:>8.4f}  "
              f"{r['win_rate']:>7.1f}%")

    fdf = df[df["n_trades"] >= MIN_TRADES]
    print(f"\n--- Filtered (>= {MIN_TRADES} trades) ---")
    print(f"  N cells passing: {len(fdf)} of {len(df)}")
    if len(fdf) >= 2:
        print(f"  Mean Sharpe:     {fdf['sharpe'].mean():+.3f}")
        print(f"  Median Sharpe:   {fdf['sharpe'].median():+.3f}")
        print(f"  Std Sharpe:      {fdf['sharpe'].std(ddof=1):.3f}")
        print(f"  Cells > 0:       {(fdf['sharpe'] > 0).sum()} of {len(fdf)}")
        print(f"  Mean win rate:   {fdf['win_rate'].mean():.1f}%")
        print(f"  Worst cell:      {fdf['sharpe'].min():+.3f}")
        print(f"  Best cell:       {fdf['sharpe'].max():+.3f}")

    # Comparison to 5.8.3 (same 3 folds, first 2 seeds for apples-to-apples)
    print(f"\n{'='*70}")
    print(f"  HEAD-TO-HEAD vs Phase 5.8.3 MLP (same 2 seeds x 3 folds subset)")
    print(f"{'='*70}")
    P583_DB = PROJECT_ROOT / "results" / "phase5_8_3" / "phase583.db"
    mlp_df = collect(P583_DB, "phase5_8_3_gate_check")
    mlp_sub = mlp_df[(mlp_df["seed"] < 2) & (mlp_df["fold_id"] < 3)]

    print(f"\n{'metric':<22} {'MLP (5.8.3)':>14} {'LSTM (5.8.4)':>14}")
    print("-" * 55)
    for label, fn in [
        ("Mean Sharpe", lambda d: d["sharpe"].mean()),
        ("Std Sharpe", lambda d: d["sharpe"].std(ddof=1)),
        ("Median Sharpe", lambda d: d["sharpe"].median()),
        ("Worst cell", lambda d: d["sharpe"].min()),
        ("Mean trades", lambda d: d["n_trades"].mean()),
        ("Mean win rate", lambda d: d["win_rate"].mean()),
        ("Cells positive", lambda d: int((d["sharpe"] > 0).sum())),
    ]:
        v_mlp = fn(mlp_sub)
        v_lstm = fn(df)
        print(f"{label:<22} {v_mlp:>+14.3f} {v_lstm:>+14.3f}")


if __name__ == "__main__":
    main()