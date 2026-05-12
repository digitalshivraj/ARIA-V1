"""
Smoke test for aria/diagnostics/statistics.py
Runs the full statistical battery on the baseline DB from Step 2.

Key test: how does each agent compare against the random baseline
once we apply proper statistical machinery?
"""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
from aria.diagnostics.statistics import (
    fetch_trade_pnls, fetch_bar_returns,
    bootstrap_sharpe_ci, bootstrap_mean_pnl_ci, bootstrap_win_rate_ci,
    sharpe_significance, compare_pnl_distributions,
    full_statistical_evaluation, print_full_evaluation,
    bonferroni_correction, benjamini_hochberg,
)

DB_PATH = Path(r"C:\Aurum_Neural_Edge\tests\_test_baselines_real.db")

print("=" * 80)
print("  Phase 5.5 Step 4 - Statistical Significance Tests")
print("  Same Jan 2024 baseline data, now with proper statistics")
print("=" * 80)

# ----------------------------------------------------------------------
# Part 1: Bootstrap CIs on the random baseline (sanity check)
# ----------------------------------------------------------------------
print("\n--- Part 1: Bootstrap CIs on baseline_random ---")
random_pnls = fetch_trade_pnls(DB_PATH, "baseline_random")
random_returns = fetch_bar_returns(DB_PATH, "baseline_random")

print(f"n_trades = {random_pnls.size},  n_bar_returns = {random_returns.size}")
print(bootstrap_mean_pnl_ci(random_pnls,  n_boot=5000))
print(bootstrap_win_rate_ci(random_pnls,  n_boot=5000))
print(bootstrap_sharpe_ci  (random_returns, n_boot=5000))

# ----------------------------------------------------------------------
# Part 2: Sharpe significance test on each baseline
# ----------------------------------------------------------------------
print("\n--- Part 2: Sharpe significance per baseline ---")
print(f"{'Agent':<24} {'Sharpe':>8} {'SE':>7} {'95% CI':>22} {'p(Lo)':>8} {'PSR':>8} {'sig?':>6}")
print("-" * 90)
for rid in ["baseline_do_nothing", "baseline_random",
            "baseline_buy_and_hold", "baseline_ma_crossover"]:
    rets = fetch_bar_returns(DB_PATH, rid)
    ss = sharpe_significance(rets, agent_name=rid, n_boot=5000)
    ci = f"[{ss.sharpe_ci_low:.3f}, {ss.sharpe_ci_high:.3f}]"
    sig = "YES" if ss.significant_at_05 else "no"
    print(f"{rid:<24} {ss.sharpe:>8.3f} {ss.sharpe_se:>7.3f} {ci:>22} "
          f"{ss.p_value_lo:>8.4f} {ss.psr:>8.4f} {sig:>6}")

# ----------------------------------------------------------------------
# Part 3: Pairwise tests - random vs every other baseline
# ----------------------------------------------------------------------
print("\n--- Part 3: random vs the other baselines (mean trade PnL) ---")
others = ["baseline_buy_and_hold", "baseline_ma_crossover"]
results = []
for b in others:
    b_pnls = fetch_trade_pnls(DB_PATH, b)
    cmp = compare_pnl_distributions(random_pnls, b_pnls,
                                    "baseline_random", b, n_boot=5000)
    results.append(cmp)
    print(cmp)

# Multiple comparison correction
p_boots = [r.p_bootstrap for r in results]
bonf = bonferroni_correction(p_boots)
bh = benjamini_hochberg(p_boots, alpha=0.05)
print(f"\nBonferroni-corrected p-values: {[f'{p:.4f}' for p in bonf]}")
print(f"BH significant at 5%:          {bh}")

# ----------------------------------------------------------------------
# Part 4: Full evaluation - treat random as "agent", others as "baselines"
# We don't have a trained agent that beats random yet, so this is the
# proper template for what we will run on every future trained agent.
# ----------------------------------------------------------------------
print("\n--- Part 4: full_statistical_evaluation (treating random as agent) ---")
result = full_statistical_evaluation(
    DB_PATH,
    agent_run_id="baseline_random",
    baseline_run_ids=["baseline_do_nothing",
                      "baseline_buy_and_hold",
                      "baseline_ma_crossover"],
    n_boot=5000,
)
print_full_evaluation(result)

print("\nALL STATISTICAL TESTS COMPLETED")