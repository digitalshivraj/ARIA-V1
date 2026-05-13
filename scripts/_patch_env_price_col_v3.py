"""
Fix the env init body: 
  - line 64: features must have .reset_index(drop=False)
  - line 76: price_col is a string, no .reset_index needed
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\gym\trading_env.py")
content = path.read_text(encoding="utf-8")

# Fix 1: features needs the original .reset_index treatment
old1 = "        self.features = features\n        # Auto-detect price column if not provided"
new1 = "        self.features = features.reset_index(drop=False)\n        # Auto-detect price column if not provided"
if old1 in content:
    content = content.replace(old1, new1)
    print("Fix 1 applied: features.reset_index restored")
else:
    print("Fix 1 MISS")

# Fix 2: price_col is a string, drop the trailing .reset_index(drop=False)
old2 = "self.price_col = price_col.reset_index(drop=False)"
new2 = "self.price_col = price_col"
if old2 in content:
    content = content.replace(old2, new2)
    print("Fix 2 applied: price_col assignment cleaned")
else:
    print("Fix 2 MISS")

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("trading_env.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")
