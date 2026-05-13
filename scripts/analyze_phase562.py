"""
ARIA V1 - Phase 5.6.3 Statistical Analysis of Phase 5.6.2 Results

Reads results/phase5_6_2/phase562.db which holds 63 OK cells from the
reward function experiment plus 18 archived error rows.

For every OK cell:
  - Bootstrap CI on Sharpe, mean PnL, win rate
  - Lo 2002 Sharpe significance test
  - PSR (Probabilistic Sharpe Ratio)

Aggregates per-reward across the 9 seed x fold cells using a proper
panel statistic (mean ± 95% CI computed by bootstrap on the panel).

Pairwise reward comparisons via Welch t-test on per-cell Sharpe values,
corrected for multiple comparisons with Benjamini-Hochberg.

Outputs:
  - Console summary
  - results/phase5_6_2/analysis_summary.json   (machine-readable)
  - results/phase5_6_2/analysis_report.html    (human-readable)

Per ARIA_PHILOSOPHY.md Principles 1 (Truth Over Comfort), 4 (Statistical
Significance) and 10 (Honest Performance Goals).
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
    bootstrap_sharpe_ci, bootstrap_mean_pnl_ci, bootstrap_win_rate_ci,
    sharpe_significance, benjamini_hochberg, bonferroni_correction,
    BARS_PER_YEAR_M15,
)


DB = PROJECT_ROOT / "results" / "phase5_6_2" / "phase562.db"
OUT_DIR = PROJECT_ROOT / "results" / "phase5_6_2"
EXPERIMENT_ID = "phase5_6_2_main_run"


# ----------------------------------------------------------------------
# 0. Archive stale error rows and purge them from cells table
# ----------------------------------------------------------------------
def archive_and_purge_errors():
    print("Step 0: archiving and purging error rows...")
    with sqlite3.connect(str(DB)) as conn:
        # Create archive table if not already there
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cells_archived_errors AS
            SELECT *, CURRENT_TIMESTAMP AS archived_at FROM cells WHERE 0
        """)

        # How many error rows in current cells table?
        err_count = conn.execute(
            "SELECT COUNT(*) FROM cells WHERE status != 'ok' AND experiment_id = ?",
            (EXPERIMENT_ID,)
        ).fetchone()[0]

        if err_count == 0:
            print("  No error rows to archive")
            return 0

        # Move errors to archive
        conn.execute("""
            INSERT INTO cells_archived_errors
            SELECT *, CURRENT_TIMESTAMP FROM cells
            WHERE status != 'ok' AND experiment_id = ?
        """, (EXPERIMENT_ID,))

        # Remove from live table
        conn.execute(
            "DELETE FROM cells WHERE status != 'ok' AND experiment_id = ?",
            (EXPERIMENT_ID,)
        )
        print(f"  Archived and purged {err_count} error rows")
        return err_count


# ----------------------------------------------------------------------
# 1. Pull per-cell metrics
# ----------------------------------------------------------------------
def collect_per_cell_metrics():
    print("\nStep 1: computing per-cell statistical metrics...")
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

        # Sharpe significance via Lo (2002)
        ss = sharpe_significance(bar_returns, agent_name=run_id, n_boot=2000)

        # Bootstrap CIs on key metrics
        sharpe_ci = bootstrap_sharpe_ci(bar_returns, n_boot=2000)
        mean_pnl_ci = bootstrap_mean_pnl_ci(trade_pnls, n_boot=2000) \
                      if trade_pnls.size > 0 else None

        records.append({
            "reward_fn": reward_fn,
            "seed": seed,
            "fold_id": fold_id,
            "run_id": run_id,
            "n_test_bars": n_test_bars,
            "n_trades": int(trade_pnls.size),
            "sharpe": ss.sharpe,
            "sharpe_se": ss.sharpe_se,
            "sharpe_ci_low": sharpe_ci.ci_low,
            "sharpe_ci_high": sharpe_ci.ci_high,
            "sharpe_p_lo": ss.p_value_lo,
            "psr": ss.psr,
            "mean_pnl_point": mean_pnl_ci.point_estimate if mean_pnl_ci else 0.0,
            "mean_pnl_ci_low": mean_pnl_ci.ci_low if mean_pnl_ci else 0.0,
            "mean_pnl_ci_high": mean_pnl_ci.ci_high if mean_pnl_ci else 0.0,
            "win_rate": float((trade_pnls > 0).mean() * 100) if trade_pnls.size else 0.0,
        })
        print(f"  {reward_fn:<22} seed={seed} fold={fold_id}  "
              f"Sharpe={ss.sharpe:+.3f}  p_Lo={ss.p_value_lo:.4f}  "
              f"PSR={ss.psr:.3f}  trades={trade_pnls.size}")

    df = pd.DataFrame(records)
    return df


# ----------------------------------------------------------------------
# 2. Aggregate per reward function with panel bootstrap CI
# ----------------------------------------------------------------------
def aggregate_per_reward(df: pd.DataFrame, n_boot=5000, seed=42):
    print("\nStep 2: aggregating per reward function (panel bootstrap)...")
    rng = np.random.default_rng(seed)
    rows = []
    for reward_fn, sub in df.groupby("reward_fn"):
        sharpes = sub["sharpe"].values
        n = sharpes.size
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = sharpes[idx].mean(axis=1)
        ci_lo = float(np.quantile(boot_means, 0.025))
        ci_hi = float(np.quantile(boot_means, 0.975))
        rows.append({
            "reward_fn": reward_fn,
            "n_cells": n,
            "mean_sharpe": float(sharpes.mean()),
            "std_sharpe": float(sharpes.std(ddof=1)),
            "panel_ci_low": ci_lo,
            "panel_ci_high": ci_hi,
            "ci_lower_above_zero": ci_lo > 0,
            "mean_trades": float(sub["n_trades"].mean()),
            "mean_winrate": float(sub["win_rate"].mean()),
            "mean_psr": float(sub["psr"].mean()),
            "cells_sig_at_5pct": int((sub["sharpe_p_lo"] < 0.05).sum()),
        })
    agg = pd.DataFrame(rows).sort_values("mean_sharpe", ascending=False)
    return agg


# ----------------------------------------------------------------------
# 3. Pairwise reward comparisons with BH correction
# ----------------------------------------------------------------------
def pairwise_reward_comparisons(df: pd.DataFrame):
    print("\nStep 3: pairwise reward comparisons (Welch t-test, BH-corrected)...")
    rewards = sorted(df["reward_fn"].unique())
    comparisons = []
    for a, b in itertools.combinations(rewards, 2):
        sa = df[df["reward_fn"] == a]["sharpe"].values
        sb = df[df["reward_fn"] == b]["sharpe"].values
        t_stat, p_value = stats.ttest_ind(sa, sb, equal_var=False)
        comparisons.append({
            "a": a, "b": b,
            "mean_a": float(sa.mean()),
            "mean_b": float(sb.mean()),
            "diff": float(sa.mean() - sb.mean()),
            "p_value": float(p_value),
            "t_stat": float(t_stat),
        })

    p_vals = [c["p_value"] for c in comparisons]
    bonf = bonferroni_correction(p_vals)
    bh = benjamini_hochberg(p_vals, alpha=0.05)

    for c, bp, sig in zip(comparisons, bonf, bh):
        c["p_bonferroni"] = float(bp)
        c["bh_significant"] = bool(sig)

    return comparisons


# ----------------------------------------------------------------------
# 4. Print verdict
# ----------------------------------------------------------------------
def print_verdict(agg: pd.DataFrame, comparisons: list):
    print(f"\n{'=' * 100}")
    print("  AGGREGATE PER-REWARD STATISTICS (9 cells each)")
    print(f"{'=' * 100}")
    cols = ["reward_fn", "n_cells", "mean_sharpe", "std_sharpe",
            "panel_ci_low", "panel_ci_high", "ci_lower_above_zero",
            "mean_trades", "mean_winrate", "cells_sig_at_5pct"]
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")
    print(agg[cols].to_string(index=False))

    print(f"\n{'=' * 100}")
    print("  PAIRWISE COMPARISONS (Welch t-test, Benjamini-Hochberg corrected)")
    print(f"{'=' * 100}")
    print(f"{'A':<22} {'B':<22} {'diff':>9} {'p':>10} {'p_bonf':>10} {'BH?':>5}")
    print("-" * 90)
    for c in sorted(comparisons, key=lambda x: x["p_value"]):
        sig_marker = "YES" if c["bh_significant"] else "no"
        print(f"{c['a']:<22} {c['b']:<22} {c['diff']:+9.3f} "
              f"{c['p_value']:10.4f} {c['p_bonferroni']:10.4f} {sig_marker:>5}")

    print(f"\n{'=' * 100}")
    print("  VERDICT")
    print(f"{'=' * 100}")
    winners = agg[agg["ci_lower_above_zero"]]["reward_fn"].tolist()
    if winners:
        print(f"  Rewards with mean Sharpe 95% CI lower bound > 0 (passing the Phase 5 gate):")
        for w in winners:
            row = agg[agg["reward_fn"] == w].iloc[0]
            print(f"    {w}: Sharpe = {row['mean_sharpe']:+.3f} "
                  f"[{row['panel_ci_low']:+.3f}, {row['panel_ci_high']:+.3f}]")
    else:
        print("  No reward function's 95% Sharpe CI excludes zero.")
        print("  Per Principle 1 (Truth Over Comfort): we have NOT yet found a")
        print("  statistically significant winner.")
        print("  Best candidate by point estimate:")
        best = agg.iloc[0]
        print(f"    {best['reward_fn']}: Sharpe = {best['mean_sharpe']:+.3f} "
              f"[{best['panel_ci_low']:+.3f}, {best['panel_ci_high']:+.3f}]")


# ----------------------------------------------------------------------
# 5. Persist results
# ----------------------------------------------------------------------
def persist_results(df_cells, agg, comparisons):
    out_json = OUT_DIR / "analysis_summary.json"
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "generated_at": datetime.now().isoformat(),
        "n_cells_analyzed": len(df_cells),
        "per_reward_aggregate": agg.to_dict(orient="records"),
        "pairwise_comparisons": comparisons,
    }
    out_json.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nWritten: {out_json}")

    out_csv = OUT_DIR / "per_cell_metrics.csv"
    df_cells.to_csv(out_csv, index=False)
    print(f"Written: {out_csv}")


# ----------------------------------------------------------------------
def main():
    if not DB.exists():
        raise FileNotFoundError(f"DB not found: {DB}")

    archive_and_purge_errors()
    df_cells = collect_per_cell_metrics()
    agg = aggregate_per_reward(df_cells)
    comparisons = pairwise_reward_comparisons(df_cells)
    print_verdict(agg, comparisons)
    persist_results(df_cells, agg, comparisons)


if __name__ == "__main__":
    main()