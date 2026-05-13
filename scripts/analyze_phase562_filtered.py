"""
ARIA V1 - Phase 5.6.3 Filtered Analysis

Re-runs the verdict from analyze_phase562.py but applies the Phase 5 final
gate behavioural criterion: only cells with >= 200 trades count.

A reward function that "wins" by teaching the agent not to trade is not
producing skill. This filter forces us to look only at agents that are
actually trading.

Per ARIA_PHILOSOPHY.md Principle 1 (Truth Over Comfort) and Principle 10
(Honest Performance Goals).

Outputs:
  - Console verdict with filter applied
  - results/phase5_6_2/filtered_analysis.json
  - results/phase5_6_2/filtered_per_cell.csv
"""
import sys
import json
import math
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

DB = PROJECT_ROOT / "results" / "phase5_6_2" / "phase562.db"
OUT_DIR = PROJECT_ROOT / "results" / "phase5_6_2"
EXPERIMENT_ID = "phase5_6_2_main_run"
MIN_TRADES = 200   # Phase 5 final gate behavioural floor


# ----------------------------------------------------------------------
def collect_per_cell_metrics():
    print("Collecting per-cell metrics...")
    with sqlite3.connect(str(DB)) as conn:
        cells = conn.execute(
            "SELECT reward_fn, seed, fold_id, run_id, n_test_bars "
            "FROM cells WHERE experiment_id = ? AND status = 'ok' "
            "ORDER BY reward_fn, seed, fold_id",
            (EXPERIMENT_ID,)
        ).fetchall()

    records = []
    for reward_fn, seed, fold_id, run_id, n_test_bars in cells:
        bar_returns = fetch_bar_returns(DB, run_id)
        trade_pnls = fetch_trade_pnls(DB, run_id)
        ss = sharpe_significance(bar_returns, agent_name=run_id, n_boot=2000)
        records.append({
            "reward_fn": reward_fn,
            "seed": seed,
            "fold_id": fold_id,
            "run_id": run_id,
            "n_test_bars": n_test_bars,
            "n_trades": int(trade_pnls.size),
            "sharpe": ss.sharpe,
            "sharpe_p_lo": ss.p_value_lo,
            "psr": ss.psr,
            "win_rate": float((trade_pnls > 0).mean() * 100) if trade_pnls.size else 0.0,
        })
    return pd.DataFrame(records)


# ----------------------------------------------------------------------
def report_filter_impact(df: pd.DataFrame):
    print(f"\n{'=' * 100}")
    print(f"  FILTER IMPACT: keeping only cells with >= {MIN_TRADES} trades")
    print(f"{'=' * 100}")
    print(f"\n{'reward_fn':<22} {'total':>6} {'pass_filter':>12} {'avg_trades_pre':>16} {'avg_trades_post':>16}")
    print("-" * 80)
    impact = []
    for reward_fn, sub in df.groupby("reward_fn"):
        pre = sub
        post = sub[sub["n_trades"] >= MIN_TRADES]
        avg_pre = float(pre["n_trades"].mean())
        avg_post = float(post["n_trades"].mean()) if len(post) > 0 else 0.0
        impact.append({
            "reward_fn": reward_fn,
            "total": len(pre),
            "pass_filter": len(post),
            "avg_trades_pre": avg_pre,
            "avg_trades_post": avg_post,
        })
        print(f"{reward_fn:<22} {len(pre):>6} {len(post):>12} "
              f"{avg_pre:>16.1f} {avg_post:>16.1f}")
    return impact


# ----------------------------------------------------------------------
def aggregate_filtered(df: pd.DataFrame, n_boot=5000, seed=42):
    print(f"\n{'=' * 100}")
    print(f"  FILTERED AGGREGATE (cells with >= {MIN_TRADES} trades only)")
    print(f"{'=' * 100}")

    rng = np.random.default_rng(seed)
    rows = []
    for reward_fn, sub in df.groupby("reward_fn"):
        sub_f = sub[sub["n_trades"] >= MIN_TRADES]
        n = len(sub_f)
        if n == 0:
            rows.append({
                "reward_fn": reward_fn,
                "n_cells_passing": 0,
                "mean_sharpe": float("nan"),
                "std_sharpe": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "ci_lower_above_zero": False,
                "mean_trades": float("nan"),
                "mean_winrate": float("nan"),
            })
            continue

        sharpes = sub_f["sharpe"].values
        if n >= 2:
            idx = rng.integers(0, n, size=(n_boot, n))
            boot_means = sharpes[idx].mean(axis=1)
            ci_lo = float(np.quantile(boot_means, 0.025))
            ci_hi = float(np.quantile(boot_means, 0.975))
            std = float(sharpes.std(ddof=1))
        else:
            ci_lo = ci_hi = float(sharpes[0])
            std = 0.0

        rows.append({
            "reward_fn": reward_fn,
            "n_cells_passing": n,
            "mean_sharpe": float(sharpes.mean()),
            "std_sharpe": std,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "ci_lower_above_zero": ci_lo > 0,
            "mean_trades": float(sub_f["n_trades"].mean()),
            "mean_winrate": float(sub_f["win_rate"].mean()),
        })

    agg = pd.DataFrame(rows).sort_values("mean_sharpe", ascending=False, na_position="last")
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}" if pd.notna(x) else "  nan  ")
    cols = ["reward_fn", "n_cells_passing", "mean_sharpe", "std_sharpe",
            "ci_low", "ci_high", "ci_lower_above_zero",
            "mean_trades", "mean_winrate"]
    print(agg[cols].to_string(index=False))
    return agg


# ----------------------------------------------------------------------
def verdict(agg: pd.DataFrame, df_all: pd.DataFrame):
    print(f"\n{'=' * 100}")
    print(f"  FILTERED VERDICT")
    print(f"{'=' * 100}")

    survivors = agg[agg["n_cells_passing"] >= 2]
    print(f"\n  Rewards with >=2 surviving cells: {len(survivors)} of {len(agg)}")

    if len(survivors) == 0:
        print("\n  No reward function produced 2+ cells with the minimum trade activity.")
        print("  This experiment has NO valid trading agents to compare.")
        return

    pos_lower = survivors[survivors["ci_lower_above_zero"]]
    print(f"  Survivors with 95% CI excluding zero: {len(pos_lower)}")

    if len(pos_lower) > 0:
        print(f"\n  PASSED THE GATE:")
        for _, row in pos_lower.iterrows():
            print(f"    {row['reward_fn']:<22}  "
                  f"Sharpe = {row['mean_sharpe']:+.3f}  "
                  f"CI = [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]  "
                  f"n_cells = {int(row['n_cells_passing'])}  "
                  f"avg_trades = {row['mean_trades']:.0f}")
    else:
        print(f"\n  NO REWARD FUNCTION PASSED THE GATE.")
        print(f"  Best survivor by point estimate:")
        best = survivors.iloc[0]
        print(f"    {best['reward_fn']:<22}  "
              f"Sharpe = {best['mean_sharpe']:+.3f}  "
              f"CI = [{best['ci_low']:+.3f}, {best['ci_high']:+.3f}]  "
              f"n_cells = {int(best['n_cells_passing'])}")
        print(f"\n  Per Principle 1: we acknowledge this experiment failed to")
        print(f"  identify a reward function that produces statistically")
        print(f"  significant trading skill at 500K timesteps.")


# ----------------------------------------------------------------------
def persist(df_all, agg, impact):
    df_filtered = df_all[df_all["n_trades"] >= MIN_TRADES]
    out_csv = OUT_DIR / "filtered_per_cell.csv"
    df_filtered.to_csv(out_csv, index=False)
    print(f"\nWritten: {out_csv}")

    out_json = OUT_DIR / "filtered_analysis.json"
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "generated_at": datetime.now().isoformat(),
        "min_trades_filter": MIN_TRADES,
        "filter_impact": impact,
        "filtered_aggregate": agg.replace({np.nan: None}).to_dict(orient="records"),
    }
    out_json.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Written: {out_json}")


# ----------------------------------------------------------------------
def main():
    df_all = collect_per_cell_metrics()
    impact = report_filter_impact(df_all)
    agg = aggregate_filtered(df_all)
    verdict(agg, df_all)
    persist(df_all, agg, impact)


if __name__ == "__main__":
    main()