"""
Phase 5.8.3 Final Verdict - 5 seeds x 5 folds gate check.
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
DB = PROJECT_ROOT / "results" / "phase5_8_3" / "phase583.db"
EXP = "phase5_8_3_gate_check"


def collect():
    with sqlite3.connect(str(DB)) as conn:
        cells = conn.execute(
            "SELECT seed, fold_id, run_id FROM cells "
            "WHERE experiment_id=? AND status='ok' ORDER BY seed, fold_id",
            (EXP,)
        ).fetchall()
    rows = []
    for seed, fold_id, run_id in cells:
        rets = fetch_bar_returns(DB, run_id)
        pnls = fetch_trade_pnls(DB, run_id)
        ss = sharpe_significance(rets, agent_name=run_id, n_boot=2000)
        rows.append({
            "seed": seed, "fold_id": fold_id,
            "n_trades": int(pnls.size),
            "sharpe": ss.sharpe,
            "p_lo": ss.p_value_lo,
            "win_rate": float((pnls > 0).mean() * 100) if pnls.size else 0.0,
        })
    return pd.DataFrame(rows)


def print_per_cell(df):
    print(f"\n{'='*70}")
    print(f"  PER-CELL SHARPES (5 seeds x 5 folds = 25 cells)")
    print(f"{'='*70}")
    grid = df.pivot(index="seed", columns="fold_id", values="sharpe")
    trd = df.pivot(index="seed", columns="fold_id", values="n_trades")
    print("\nSharpe per cell:")
    print(grid.to_string(float_format=lambda x: f"{x:+.2f}"))
    print("\nTrades per cell:")
    print(trd.to_string(float_format=lambda x: f"{x:5.0f}"))


def filter_summary(df):
    print(f"\n{'='*70}")
    print(f"  FILTERED PANEL (cells with >= {MIN_TRADES} trades)")
    print(f"{'='*70}")
    fdf = df[df["n_trades"] >= MIN_TRADES]
    print(f"  N cells passing:    {len(fdf)} of {len(df)}")
    if len(fdf) < 2:
        return fdf, None
    rng = np.random.default_rng(42)
    sharpes = fdf["sharpe"].values
    idx = rng.integers(0, len(sharpes), size=(5000, len(sharpes)))
    boots = sharpes[idx].mean(axis=1)
    ci_lo = float(np.quantile(boots, 0.025))
    ci_hi = float(np.quantile(boots, 0.975))
    print(f"  Mean Sharpe:        {fdf['sharpe'].mean():+.3f}")
    print(f"  Median Sharpe:      {fdf['sharpe'].median():+.3f}")
    print(f"  Std Sharpe:         {fdf['sharpe'].std(ddof=1):.3f}")
    print(f"  95% CI (panel):     [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"  CI excludes zero:   {'YES' if ci_lo > 0 else 'no'}")
    print(f"  Cells > 0:          {(fdf['sharpe'] > 0).sum()} of {len(fdf)}")
    print(f"  Worst cell:         {fdf['sharpe'].min():+.3f}")
    print(f"  Best cell:          {fdf['sharpe'].max():+.3f}")
    print(f"  Mean trades:        {fdf['n_trades'].mean():.0f}")
    print(f"  Mean winrate:       {fdf['win_rate'].mean():.1f}%")
    return fdf, (ci_lo, ci_hi)


def per_fold_breakdown(df):
    print(f"\n{'='*70}")
    print(f"  PER-FOLD BREAKDOWN (averaged across 5 seeds)")
    print(f"{'='*70}")
    g = df.groupby("fold_id").agg(
        n_cells=("sharpe", "count"),
        mean_sharpe=("sharpe", "mean"),
        std_sharpe=("sharpe", "std"),
        n_positive=("sharpe", lambda s: (s > 0).sum()),
        mean_trades=("n_trades", "mean"),
    )
    print(g.to_string())


def per_seed_breakdown(df):
    print(f"\n{'='*70}")
    print(f"  PER-SEED BREAKDOWN (averaged across 5 folds)")
    print(f"{'='*70}")
    g = df.groupby("seed").agg(
        n_cells=("sharpe", "count"),
        mean_sharpe=("sharpe", "mean"),
        std_sharpe=("sharpe", "std"),
        n_positive=("sharpe", lambda s: (s > 0).sum()),
        mean_trades=("n_trades", "mean"),
    )
    print(g.to_string())


def verdict(df, ci):
    print(f"\n{'='*70}")
    print(f"  PHASE 5.8.3 GATE CHECK VERDICT")
    print(f"{'='*70}")
    fdf = df[df["n_trades"] >= MIN_TRADES]
    n_active = len(fdf)
    worst = fdf["sharpe"].min() if n_active > 0 else float("nan")
    mean_all = df["sharpe"].mean()
    ci_lo = ci[0] if ci else None

    # Phase 5 final gate criteria
    print(f"\n  Phase 5 Final Gate Criteria:")
    print(f"    [{'X' if n_active >= 16 else ' '}] >= 16/25 cells trading meaningfully (got {n_active})")
    print(f"    [{'X' if worst > -3.0 else ' '}] No cell below -3.0 Sharpe (worst: {worst:+.3f})")
    print(f"    [{'X' if ci_lo and ci_lo > 0 else ' '}] Filtered Sharpe CI > 0 (got {ci_lo:+.3f} as lower bound)" if ci_lo else "    [ ] CI not computable")

    # Per-fold consistency
    fold_means = df.groupby("fold_id")["sharpe"].mean()
    folds_positive = (fold_means > 0).sum()
    print(f"    [{'X' if folds_positive >= 3 else ' '}] >= 3/5 folds positive on average (got {folds_positive})")

    print(f"\n  Decision:")
    gate_passed = (n_active >= 16 and ci_lo is not None and ci_lo > 0
                    and worst > -3.0 and folds_positive >= 3)
    if gate_passed:
        print("    GATE PASSED. Strategy has demonstrated alpha at 5x5 scale.")
        print("    NEXT: Build broker abstraction (Phase 5.7.5.alpha), then Phase 5.9.")
    else:
        print("    GATE NOT PASSED. Strategy does not yet demonstrate edge at proper scale.")
        print("    Architect decision was: defer broker abstraction, focus on strategy.")
        print("    NEXT: triage on per-cell pattern. Common paths:")
        print("      - If variance still high -> Phase 5.8.4 LSTM (RecurrentPPO)")
        print("      - If trade counts dropping -> tune MAE penalty coefficient")
        print("      - If specific seeds bad -> investigate seed sensitivity")


def main():
    print("Collecting per-cell metrics from Phase 5.8.3...")
    df = collect()
    print_per_cell(df)
    fdf, ci = filter_summary(df)
    per_fold_breakdown(df)
    per_seed_breakdown(df)
    verdict(df, ci)


if __name__ == "__main__":
    main()