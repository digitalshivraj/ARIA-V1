"""
Make the `results/` ignore rule anchored to root only,
so docs/results/ is tracked.
"""
from pathlib import Path

p = Path(r"C:\Aurum_Neural_Edge\.gitignore")
content = p.read_text(encoding="utf-8")

old = "# Phase 5.6.2 results - large runtime artifacts\nresults/"
new = "# Phase 5.6.2 results - large runtime artifacts (root only)\n/results/"

if old in content:
    content = content.replace(old, new)
    p.write_text(content, encoding="utf-8")
    print("Patched: results/ -> /results/ (anchored to root)")
else:
    print("Pattern not found - check manually")

# Also dedupe the duplicated tests/reports/ block
content2 = p.read_text(encoding="utf-8")
dup = "# Generated HTML reports - regenerable from DB\ntests/reports/\n# Generated HTML reports - regenerable from DB\ntests/reports/"
clean = "# Generated HTML reports - regenerable from DB\ntests/reports/"
if dup in content2:
    p.write_text(content2.replace(dup, clean), encoding="utf-8")
    print("Patched: deduplicated tests/reports/ entry")