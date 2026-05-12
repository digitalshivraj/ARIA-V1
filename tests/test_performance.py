"""
Smoke test for PerformanceAnalyzer.
Uses the baseline DB from Step 2 (4 runs, 2000 bars each, Jan 2024).
"""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")
from aria.diagnostics.performance import (
    PerformanceAnalyzer, print_report, compare_runs
)

DB_PATH = Path(r"C:\Aurum_Neural_Edge\tests\_test_baselines_real.db")

pa = PerformanceAnalyzer(DB_PATH)

# List what's in the DB
print("Runs in DB:")
for r in pa.list_runs():
    print(f"  {r['run_id']:<32} agent={r['agent_name']:<28} trades={r['total_trades']}")

# Detailed report for each baseline
for run_id in ["baseline_do_nothing", "baseline_random",
               "baseline_buy_and_hold", "baseline_ma_crossover"]:
    metrics = pa.analyse(run_id)
    regime = pa.per_regime_breakdown(run_id)
    print_report(metrics, regime)

# Side-by-side comparison
compare_runs(DB_PATH, [
    "baseline_do_nothing",
    "baseline_random",
    "baseline_buy_and_hold",
    "baseline_ma_crossover",
])

print("\nSMOKE TEST COMPLETE")