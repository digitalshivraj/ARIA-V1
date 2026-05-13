"""
Fix the env signature properly: add price_col=None parameter.
The signature spans two lines, which is why the previous patch missed.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\gym\trading_env.py")
content = path.read_text(encoding="utf-8")

old = '''    def __init__(self, features, regime_labels, logger=None,
                 reward_fn: RewardFunction = None):'''

new = '''    def __init__(self, features, regime_labels, logger=None,
                 reward_fn: RewardFunction = None,
                 price_col: str = None):'''

if old in content:
    content = content.replace(old, new)
    path.write_text(content, encoding="utf-8")
    print("Patched: price_col parameter added to __init__ signature")
else:
    print("ERROR: pattern not found")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("trading_env.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")