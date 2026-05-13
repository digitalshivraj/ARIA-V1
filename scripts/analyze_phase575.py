"""
ARIA V1 - Phase 5.7.5 Statistical Verdict

Full Phase 5.5 stat machinery applied to the trade-pressure run.
Filtered by >=200 trades (Phase 5 gate behavioural floor).

Three things this answers:
  1. Did the pressure bonus break trade-suppression for good?
  2. Is the agent's trading any better than random?
  3. Should we tune the bonus coefficient, or move to Phase 5.8?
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

DB = PROJECT_ROOT / "results" / "phase5_7_5" / "phase575.db"
EXP = "phase5_7_5_pressure"
MIN_TRADES = 200


def collect():
    print("Collecting per-cell metrics...")
    with sqlite3.connect(str(DB)) as conn:
        cells = conn.execute(
            "SELECT reward_fn, seed, fold_id, run_id "
            "FROM cells WHERE experiment_id=? AND status='ok' "
            "ORDER BY seed, fold_id",
            (EXP,)
        ).fetchall()

    records = []
    for reward_fn, seed, fold_id, run_id in cells:
        rets = fetch_bar_returns(DB, run_id)
        pnls = fetch_trade_pnls(DB, run_id)
        ss = sharpe_significance(rets, agent_name=run_id, n_boot=2000)
        sharpe_ci = bootstrap_sharpe_ci(rets, n_boot=2000)
        records.append({
            "seed": seed, "fold_id": fold_id, "run_id": run_id,
            "n_trades": int(pnls.size),
            "sharpe": ss.sharpe,
            "sharpe_ci_low": sharpe_ci.ci_low,
            "sharpe_ci_high": sharpe_ci.ci_high,
            "sharpe_p_lo": ss.p_value_lo,
            "psr": ss.psr,
            "win_rate": float((pnls > 0).mean() * 100) if pnls.size else 0.0,
            "n_wins": int((pnls > 0).sum()) if pnls.size else 0,
            "n_losses": int((pnls < 0).sum()) if pnls.size else 0,
        })
    return pd.DataFrame(records)


def print_per_cell(df):
    print(f"\n{'='*100}")
    print(f"  PER-CELL DETAIL (Phase 5.7.5)")
    print(f"{'='*100}")
    print(f"{'cell':>8}  {'trades':>8}  {'sharpe':>8}  {'ci_low':>8}  {'ci_high':>8}  "
          f"{'p_lo':>8}  {'psr':>6}  {'winrate':>8}")
    print("-" * 90)
    for _, r in df.iterrows():
        print(f"  s{r['seed']} f{r['fold_id']}  {r['n_trades']:>8}  "
              f"{r['sharpe']:>+8.3f}  {r['sharpe_ci_low']:>+8.3f}  "
              f"{r['sharpe_ci_high']:>+8.3f}  {r['sharpe_p_lo']:>8.4f}  "
              f"{r['psr']:>6.3f}  {r['win_rate']:>7.1f}%")


def filter_summary(df):
    print(f"\n{'='*100}")
    print(f"  FILTERED AGGREGATE (cells with >= {MIN_TRADES} trades)")
    print(f"{'='*100}")
    fdf = df[df["n_trades"] >= MIN_TRADES]
    print(f"\nCells passing filter: {len(fdf)} of {len(df)}")
    if len(fdf) < 2:
        print("Insufficient surviving cells. Cannot compute CI.")
        return None

    rng = np.random.default_rng(42)
    sharpes = fdf["sharpe"].values
    n = len(sharpes)
    idx = rng.integers(0, n, size=(5000, n))
    boots = sharpes[idx].mean(axis=1)
    ci_lo = float(np.quantile(boots, 0.025))
    ci_hi = float(np.quantile(boots, 0.975))

    print(f"\n  Mean Sharpe:      {fdf['sharpe'].mean():+.3f}")
    print(f"  Std Sharpe:       {fdf['sharpe'].std(ddof=1):.3f}")
    print(f"  95% CI (panel):   [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"  CI excludes zero: {'YES' if ci_lo > 0 else 'no'}")
    print(f"  Mean trades:      {fdf['n_trades'].mean():.0f}")
    print(f"  Mean winrate:     {fdf['win_rate'].mean():.1f}%")
    print(f"  Median Sharpe:    {fdf['sharpe'].median():+.3f}")
    return fdf, ci_lo, ci_hi


def per_fold_breakdown(df):
    print(f"\n{'='*100}")
    print(f"  PER-FOLD BREAKDOWN (averaged across seeds)")
    print(f"{'='*100}")
    g = df.groupby("fold_id").agg(
        n_cells=("sharpe", "count"),
        mean_sharpe=("sharpe", "mean"),
        std_sharpe=("sharpe", "std"),
        mean_trades=("n_trades", "mean"),
        mean_winrate=("win_rate", "mean"),
    )
    print(g.to_string())


def verdict(df, ci_result):
    print(f"\n{'='*100}")
    print(f"  PHASE 5.7.5 VERDICT")
    print(f"{'='*100}")
    n_active = (df["n_trades"] >= MIN_TRADES).sum()
    print(f"\n  Active cells (>= {MIN_TRADES} trades): {n_active} of {len(df)}")

    if n_active < 2:
        print("\n  Trade-pressure mechanism failed at scale.")
        return

    print(f"  TRADE-SUPPRESSION SOLVED: {n_active}/9 cells trading meaningfully (vs 0/9 without bonus).")

    if ci_result is None:
        print("  Cannot evaluate Sharpe CI - insufficient data.")
        return

    fdf, ci_lo, ci_hi = ci_result
    if ci_lo > 0:
        print(f"\n  GATE PASSED: Filtered Sharpe CI = [{ci_lo:+.3f}, {ci_hi:+.3f}] - excludes zero.")
        print(f"  RECOMMENDATION: Lock this reward and proceed to Phase 5.8 (architecture sprint)")
        print(f"  with confidence that any further gains come from architecture, not reward fix.")
    elif ci_hi > 0:
        print(f"\n  GATE NOT PASSED, BUT NOT FAILED: CI = [{ci_lo:+.3f}, {ci_hi:+.3f}] straddles zero.")
        print(f"  The agent is not significantly profitable, but also not significantly losing.")
        print(f"  Win rate near 50% suggests commission drag is eating a small directional edge.")
        print(f"  RECOMMENDATION: Two options:")
        print(f"    (a) Tune pressure coefficient (try k=0.001) - may improve trade selectivity")
        print(f"    (b) Move to Phase 5.8 architecture upgrade now - the reward is no longer broken")
    else:
        print(f"\n  GATE FAILED: CI = [{ci_lo:+.3f}, {ci_hi:+.3f}] - clearly negative.")
        print(f"  RECOMMENDATION: Pressure coefficient too high. Try k=0.0005 or k=0.001.")


def main():
    df = collect()
    print_per_cell(df)
    ci_result = filter_summary(df)
    per_fold_breakdown(df)
    verdict(df, ci_result)


if __name__ == "__main__":
    main()