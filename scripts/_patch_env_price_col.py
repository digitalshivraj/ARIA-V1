"""
Make ARIATradingEnv use a configurable price column instead of
hardcoded 'm15_close'. Default to 'm15_close' for backwards compat,
but allow 'h1_close' or any other column to be passed.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\gym\trading_env.py")
content = path.read_text(encoding="utf-8")

# 1. Add price_col param to __init__
old_sig = "def __init__(self, features, regime_labels, logger=None, reward_fn=None"
if old_sig in content:
    new_sig = "def __init__(self, features, regime_labels, logger=None, reward_fn=None, price_col=None"
    content = content.replace(old_sig, new_sig)
    print("Patch 1 (init signature): applied")
else:
    print("Patch 1: MISS")

# 2. Store self.price_col with auto-detect fallback
needle = "self.features = features"
if needle in content:
    addition = (
        "self.features = features\n"
        "        # Auto-detect price column if not provided\n"
        "        if price_col is None:\n"
        "            for cand in ('m15_close', 'h1_close', 'close', 'Close'):\n"
        "                if cand in features.columns:\n"
        "                    price_col = cand\n"
        "                    break\n"
        "            if price_col is None:\n"
        "                raise ValueError(\n"
        "                    f'No price column found. Tried: m15_close, h1_close, close. '\n"
        "                    f'Available: {list(features.columns)[:10]}...'\n"
        "                )\n"
        "        self.price_col = price_col"
    )
    content = content.replace(needle, addition, 1)
    print("Patch 2 (price_col init): applied")
else:
    print("Patch 2: MISS")

# 3. Replace hardcoded 'm15_close' lookups with self.price_col
n_replaced = content.count('"m15_close"')
content = content.replace('"m15_close"', "self.price_col")
print(f"Patch 3: replaced {n_replaced} occurrences of \"m15_close\" with self.price_col")

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("trading_env.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")