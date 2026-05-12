"""
Smoke test for HTML report generation.
Builds per-run reports and one comparison report from the baseline DB.
"""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")
from aria.diagnostics.reports import generate_html_report, generate_comparison_html

DB_PATH = Path(r"C:\Aurum_Neural_Edge\tests\_test_baselines_real.db")
OUT_DIR = Path(r"C:\Aurum_Neural_Edge\tests\reports")
OUT_DIR.mkdir(exist_ok=True)

run_ids = [
    "baseline_do_nothing",
    "baseline_random",
    "baseline_buy_and_hold",
    "baseline_ma_crossover",
]

# Per-run reports
for rid in run_ids:
    out = generate_html_report(DB_PATH, rid, OUT_DIR / f"{rid}.html")
    print(f"Wrote: {out}")

# Comparison
cmp_out = generate_comparison_html(DB_PATH, run_ids, OUT_DIR / "comparison.html")
print(f"Wrote: {cmp_out}")

print("\nDone. Open the HTML files in a browser.")