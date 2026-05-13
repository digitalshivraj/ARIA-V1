"""
ARIA V1 - Phase 5.7.4 Head-to-Head Verdict: M15 vs H1

Compares two experiments:
  ARM A (M15 baseline):  results/phase5_6_2/phase562.db  -- differential_sharpe cells
  ARM B (H1 treatment):  results/phase5_7_4/phase574_h1.db

Applies the SAME Phase 5.5 statistical machinery to both with the SAME
>=200 trades filter. Anything else is comparing phantoms.

Per ARIA_PHILOSOPHY.md Principle 1 (Truth Over Comfort) and Principle 4
(Statistical Significance).
"""
import sys
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from aria.diagnostics.statistics import (
    fetch_trade_pnls, fetch_bar_returns,
    bootstrap_sharpe_ci, sharpe_significance,
)

MIN_TRADES = 200


def collect(db_path: Path, experiment_id: str, reward_filter: str = None):
    """Pull per-cell metrics from any experiment DB."""
    with sqlite3.connect(str(db_path)) as conn:
        q = ("SELECT reward_fn, seed, fold_id, run_id "
             "FROM cells WHERE experiment_id=? AND status='ok'")
        params = [experiment_id]
        if reward_filter:
            q += " AND reward_fn=?"
            params.append(reward_filter)
        q += " ORDER BY reward_fn, seed, fold_id"
        cells = conn.execute(q, params).fetchall()

    records = []
    for reward_fn, seed, fold_id, run_id in cells:
        rets = fetch_bar_returns(db_path, run_id)
        pnls = fetch_trade_pnls(db_path, run_id)
        ss = sharpe_significance(rets, agent_name=run_id, n_boot=2000)
        records.append({
            "reward_fn": reward_fn,
            "seed": seed,
            "fold_id": fold_id,
            "run_id": run_id,
            "n_trades": int(pnls.size),
            "sharpe": ss.sharpe,
            "sharpe_p_lo": ss.p_value_lo,
            "win_rate": float((pnls > 0).mean() * 100) if pnls.size else 0.0,
        })
    return pd.DataFrame(records)


def summarise(df: pd.DataFrame, arm_label: str):
    """Per-arm headline numbers, raw and filtered."""
    print(f"\n--- {arm_label} ---")
    print(f"Total cells: {len(df)}")
    print(f"Cells with >=1 trade: {(df['n_trades'] >= 1).sum()}")
    print(f"Cells with >={MIN_TRADES} trades: {(df['n_trades'] >= MIN_TRADES).sum()}")

    print(f"\nRaw (all cells):")
    print(f"  Mean Sharpe:  {df['sharpe'].mean():+.3f}")
    print(f"  Std Sharpe:   {df['sharpe'].std(ddof=1):.3f}")
    print(f"  Mean trades:  {df['n_trades'].mean():.1f}")
    print(f"  Trade quartiles: {df['n_trades'].quantile([0.25,0.5,0.75]).tolist()}")

    fdf = df[df['n_trades'] >= MIN_TRADES]
    print(f"\nFiltered (>= {MIN_TRADES} trades):")
    if len(fdf) < 2:
        print(f"  Only {len(fdf)} cells survive the filter - CANNOT COMPUTE CI")
        return None
    print(f"  N cells:      {len(fdf)}")
    print(f"  Mean Sharpe:  {fdf['sharpe'].mean():+.3f}")
    print(f"  Std Sharpe:   {fdf['sharpe'].std(ddof=1):.3f}")
    return fdf


def headtohead(m15_fdf, h1_fdf):
    print(f"\n{'='*80}")
    print(f"  HEAD-TO-HEAD: M15 vs H1 (filtered Sharpe distributions)")
    print(f"{'='*80}")

    if m15_fdf is None or h1_fdf is None:
        print("\nOne or both arms had insufficient trading cells to compare.")
        print("This is itself a finding: at least one arm has agents that")
        print("collapsed to inaction.")
        return

    if len(m15_fdf) < 2 or len(h1_fdf) < 2:
        print("\nNot enough surviving cells in at least one arm for a t-test.")
        return

    t_stat, p_value = stats.ttest_ind(
        m15_fdf['sharpe'].values, h1_fdf['sharpe'].values, equal_var=False
    )
    diff = h1_fdf['sharpe'].mean() - m15_fdf['sharpe'].mean()
    print(f"\nH1 mean - M15 mean = {diff:+.3f} Sharpe")
    print(f"Welch t-stat:        {t_stat:+.3f}")
    print(f"p-value:             {p_value:.4f}")
    print(f"Significant @ 0.05?  {'YES' if p_value < 0.05 else 'NO'}")


def per_cell_table(m15_df, h1_df):
    """Side-by-side trade counts so we can see if either arm is suppressing trades."""
    print(f"\n{'='*80}")
    print(f"  PER-CELL TRADE COUNTS  (seed, fold)")
    print(f"{'='*80}")
    print(f"{'cell':>10}    {'M15 trades':>12} {'M15 Sharpe':>12}    {'H1 trades':>12} {'H1 Sharpe':>12}")
    print("-" * 80)
    for (s, f), m_row in m15_df.set_index(['seed', 'fold_id']).iterrows():
        if (s, f) in h1_df.set_index(['seed', 'fold_id']).index:
            h_row = h1_df.set_index(['seed', 'fold_id']).loc[(s, f)]
            print(f"  s{s} f{f}   {m_row['n_trades']:>12} {m_row['sharpe']:>+12.3f}   "
                  f"{h_row['n_trades']:>12} {h_row['sharpe']:>+12.3f}")


def verdict(m15_fdf, h1_fdf, m15_df, h1_df):
    print(f"\n{'='*80}")
    print(f"  PHASE 5.7.4 VERDICT")
    print(f"{'='*80}")

    m15_n_active = (m15_df['n_trades'] >= MIN_TRADES).sum()
    h1_n_active = (h1_df['n_trades'] >= MIN_TRADES).sum()

    print(f"\n  Active cells (>= {MIN_TRADES} trades):")
    print(f"    M15 baseline arm: {m15_n_active} / {len(m15_df)}")
    print(f"    H1 treatment arm: {h1_n_active} / {len(h1_df)}")

    if h1_n_active == 0 and m15_n_active >= 2:
        print("\n  H1 collapsed to inaction in ALL cells. The new features did not")
        print("  cure the trade-suppression failure. M15 baseline is technically")
        print("  better here because it at least tries to trade.")
        print("\n  RECOMMENDATION: H1 pivot did NOT solve the bottleneck.")
        print("  Architecture upgrade (Phase 5.8) is still the right next step,")
        print("  but it should be tested on H1+features since regime separation")
        print("  is genuinely cleaner on H1.")
        return

    if h1_n_active >= 2 and m15_n_active < 2:
        print("\n  H1 arm has trading agents, M15 does not. H1 wins by default.")
        return

    if h1_n_active >= 2 and m15_n_active >= 2:
        if h1_fdf['sharpe'].mean() > m15_fdf['sharpe'].mean():
            print("\n  H1 arm has higher mean filtered Sharpe than M15.")
            print("  Statistical significance: see Welch t-test above.")
        else:
            print("\n  M15 arm has higher mean filtered Sharpe than H1.")

    if h1_n_active == 0 and m15_n_active == 0:
        print("\n  Both arms collapsed. Neither timeframe with current features")
        print("  produces trading agents. Bottleneck is architecture, confirmed.")


def main():
    print("=" * 80)
    print("  Phase 5.7.4 A/B Analysis: M15 baseline vs H1 treatment")
    print("=" * 80)

    M15_DB = PROJECT_ROOT / "results" / "phase5_6_2" / "phase562.db"
    H1_DB = PROJECT_ROOT / "results" / "phase5_7_4" / "phase574_h1.db"

    print("\nPulling M15 baseline (Phase 5.6.2 differential_sharpe cells)...")
    m15 = collect(M15_DB, "phase5_6_2_main_run", reward_filter="differential_sharpe")
    print(f"  M15 cells: {len(m15)}")

    print("\nPulling H1 treatment (Phase 5.7.4)...")
    h1 = collect(H1_DB, "phase5_7_4_h1_arm", reward_filter="differential_sharpe")
    print(f"  H1 cells: {len(h1)}")

    m15_fdf = summarise(m15, "M15 BASELINE (old features, 20 cols)")
    h1_fdf = summarise(h1, "H1 TREATMENT (new features, 32 cols)")

    per_cell_table(m15, h1)
    headtohead(m15_fdf, h1_fdf)
    verdict(m15_fdf, h1_fdf, m15, h1)


if __name__ == "__main__":
    main()