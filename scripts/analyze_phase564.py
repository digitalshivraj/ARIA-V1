"""
ARIA V1 - Phase 5.6.5 Statistical Verdict on Phase 5.6.4 Shortlist Run

Same Phase 5.5 statistical machinery as analyze_phase562_filtered.py,
applied to the 18-cell shortlist DB.
"""
import sys
import json
import sqlite3
import itertools
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from aria.diagnostics.statistics import (
    fetch_trade_pnls, fetch_bar_returns,
    bootstrap_sharpe_ci, sharpe_significance,
    benjamini_hochberg, bonferroni_correction,
)

DB = PROJECT_ROOT / "results" / "phase5_6_4" / "phase564.db"
OUT_DIR = PROJECT_ROOT / "results" / "phase5_6_4"
EXPERIMENT_ID = "phase5_6_4_shortlist_run"
MIN_TRADES = 200


def collect():
    print("Collecting per-cell metrics...")
    with sqlite3.connect(str(DB)) as conn:
        cells = conn.execute(
            "SELECT reward_fn, seed, fold_id, run_id, n_test_bars "
            "FROM cells WHERE experiment_id=? AND status='ok' "
            "ORDER BY reward_fn, seed, fold_id",
            (EXPERIMENT_ID,)
        ).fetchall()

    records = []
    for reward_fn, seed, fold_id, run_id, n_test_bars in cells:
        rets = fetch_bar_returns(DB, run_id)
        pnls = fetch_trade_pnls(DB, run_id)
        ss = sharpe_significance(rets, agent_name=run_id, n_boot=2000)
        sharpe_ci = bootstrap_sharpe_ci(rets, n_boot=2000)
        records.append({
            "reward_fn": reward_fn,
            "seed": seed,
            "fold_id": fold_id,
            "run_id": run_id,
            "n_trades": int(pnls.size),
            "sharpe": ss.sharpe,
            "sharpe_ci_low": sharpe_ci.ci_low,
            "sharpe_ci_high": sharpe_ci.ci_high,
            "sharpe_p_lo": ss.p_value_lo,
            "psr": ss.psr,
            "win_rate": float((pnls > 0).mean() * 100) if pnls.size else 0.0,
        })
        print(f"  {reward_fn:<22} s{seed} f{fold_id}  "
              f"Sharpe={ss.sharpe:+.3f}  p={ss.p_value_lo:.4f}  trades={pnls.size}")
    return pd.DataFrame(records)


def filter_impact(df):
    print(f"\n{'='*90}")
    print(f"  FILTER IMPACT (>= {MIN_TRADES} trades)")
    print(f"{'='*90}")
    print(f"{'reward_fn':<22} {'total':>6} {'pass':>6} {'avg_trades_pre':>16} {'avg_trades_post':>16}")
    print("-" * 70)
    for reward_fn, sub in df.groupby("reward_fn"):
        post = sub[sub["n_trades"] >= MIN_TRADES]
        print(f"{reward_fn:<22} {len(sub):>6} {len(post):>6} "
              f"{sub['n_trades'].mean():>16.1f} "
              f"{(post['n_trades'].mean() if len(post)>0 else 0):>16.1f}")


def aggregate(df, n_boot=5000, seed=42):
    print(f"\n{'='*90}")
    print(f"  FILTERED AGGREGATE (cells with >= {MIN_TRADES} trades only)")
    print(f"{'='*90}")

    rng = np.random.default_rng(seed)
    rows = []
    for reward_fn, sub in df.groupby("reward_fn"):
        sub_f = sub[sub["n_trades"] >= MIN_TRADES]
        n = len(sub_f)
        if n == 0:
            rows.append({
                "reward_fn": reward_fn, "n_cells_passing": 0,
                "mean_sharpe": float("nan"), "std_sharpe": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"),
                "ci_lower_above_zero": False,
                "mean_trades": float("nan"), "mean_winrate": float("nan"),
            })
            continue
        sharpes = sub_f["sharpe"].values
        if n >= 2:
            idx = rng.integers(0, n, size=(n_boot, n))
            boots = sharpes[idx].mean(axis=1)
            lo = float(np.quantile(boots, 0.025))
            hi = float(np.quantile(boots, 0.975))
            std = float(sharpes.std(ddof=1))
        else:
            lo = hi = float(sharpes[0]); std = 0.0
        rows.append({
            "reward_fn": reward_fn, "n_cells_passing": n,
            "mean_sharpe": float(sharpes.mean()), "std_sharpe": std,
            "ci_low": lo, "ci_high": hi,
            "ci_lower_above_zero": lo > 0,
            "mean_trades": float(sub_f["n_trades"].mean()),
            "mean_winrate": float(sub_f["win_rate"].mean()),
        })
    agg = pd.DataFrame(rows).sort_values("mean_sharpe", ascending=False, na_position="last")
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}" if pd.notna(x) else "  nan  ")
    cols = ["reward_fn","n_cells_passing","mean_sharpe","std_sharpe",
            "ci_low","ci_high","ci_lower_above_zero","mean_trades","mean_winrate"]
    print(agg[cols].to_string(index=False))
    return agg


def verdict(agg):
    print(f"\n{'='*90}")
    print(f"  PHASE 5.6.4 VERDICT")
    print(f"{'='*90}")
    survivors = agg[agg["n_cells_passing"] >= 2]
    if len(survivors) == 0:
        print("\n  ZERO reward functions have >= 2 cells with >= 200 trades.")
        print("  Both shortlisted rewards FAILED at 2M timesteps.")
        return
    pass_gate = survivors[survivors["ci_lower_above_zero"]]
    if len(pass_gate) == 0:
        print("\n  NO REWARD FUNCTION PASSED THE GATE at 2M timesteps.")
        print("  The Phase 5.6.4 hypothesis - that more training would rescue")
        print("  these candidates - is REJECTED by the data.")
        for _, r in survivors.iterrows():
            print(f"    {r['reward_fn']:<22}  Sharpe={r['mean_sharpe']:+.3f}  "
                  f"CI=[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                  f"n={int(r['n_cells_passing'])}")
    else:
        for _, r in pass_gate.iterrows():
            print(f"  PASSED: {r['reward_fn']:<22}  "
                  f"Sharpe={r['mean_sharpe']:+.3f}  "
                  f"CI=[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")


def main():
    df = collect()
    filter_impact(df)
    agg = aggregate(df)
    verdict(agg)
    out = OUT_DIR / "filtered_per_cell.csv"
    df[df["n_trades"] >= MIN_TRADES].to_csv(out, index=False)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()