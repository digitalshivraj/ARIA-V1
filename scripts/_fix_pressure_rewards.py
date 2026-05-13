"""
Fix: my new reward classes override __call__ but the base class uses
compute(). Rename the override method.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\agents\rewards.py")
content = path.read_text(encoding="utf-8")

# Inside the two new classes only, change `def __call__(self, ctx:` -> `def compute(self, ctx:`
old = 'def __call__(self, ctx: "RewardContext") -> float:'
new = 'def compute(self, ctx: "RewardContext") -> float:'

n = content.count(old)
content = content.replace(old, new)
print(f"Renamed {n} occurrences of __call__ to compute")

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("rewards.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")