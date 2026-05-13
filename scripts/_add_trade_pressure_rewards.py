"""
Add two trade-pressure reward variants to aria/agents/rewards.py:
  - differential_sharpe_with_pressure
  - raw_return_with_pressure

Each adds a small positive bonus per non-HOLD action to counteract the
PPO policy collapse to inaction. Coefficient calibrated to ~30-50% of
per-trade commission gradient.

Per ARIA_PHILOSOPHY.md Principle 9 (Race Car, Not Sedan): we add a
new reward, we do NOT modify existing ones. Old experiments remain
reproducible.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\agents\rewards.py")
content = path.read_text(encoding="utf-8")

# --- 1. Append the two new reward classes before the registry block ---
registry_marker = "REWARD_REGISTRY = {"

new_classes = '''
# ----------------------------------------------------------------------
# Trade-pressure reward wrappers (Phase 5.7.5)
# ----------------------------------------------------------------------
# Diagnosis (Phase 5.7.4 verdict): PPO + differential_sharpe + low-cost
# env produces policy collapse to inaction. Every trade is a certain
# small loss; holding flat is zero variance. The agent learns "do nothing"
# as the safest local optimum.
#
# Fix: add a small positive bonus per non-HOLD action. Calibrated so that:
#   - A randomly-losing trade is still net-negative (no encouragement of noise)
#   - A trade with even tiny alpha is net-positive (encouragement of edge)
#
# Default coefficient 0.002 ~= 30% of typical per-step diff-sharpe magnitude.


class DifferentialSharpeWithPressure(RewardFunction):
    """Differential Sharpe + per-action trade-pressure bonus."""
    name = "differential_sharpe_with_pressure"

    def __init__(self, eta: float = 0.01, pressure: float = 0.002):
        self.eta = eta
        self.pressure = pressure
        self.A = 0.0
        self.B = 0.0
        self.initialised = False

    def reset(self):
        self.A = 0.0
        self.B = 0.0
        self.initialised = False

    def __call__(self, ctx: "RewardContext") -> float:
        # Same differential Sharpe core as DifferentialSharpeReward
        r = ctx.step_return
        if not self.initialised:
            self.A = r
            self.B = r * r
            self.initialised = True
            base = 0.0
        else:
            dA = r - self.A
            dB = r * r - self.B
            denom = (self.B - self.A * self.A) ** 1.5
            if denom < 1e-9:
                base = 0.0
            else:
                base = (self.B * dA - 0.5 * self.A * dB) / denom
            self.A += self.eta * dA
            self.B += self.eta * dB

        bonus = self.pressure if ctx.action != 0 else 0.0
        return base + bonus


class RawReturnWithPressure(RewardFunction):
    """Raw step return + per-action trade-pressure bonus."""
    name = "raw_return_with_pressure"

    def __init__(self, pressure: float = 0.002):
        self.pressure = pressure

    def __call__(self, ctx: "RewardContext") -> float:
        bonus = self.pressure if ctx.action != 0 else 0.0
        return ctx.step_return + bonus


'''

# Insert the new classes right before the registry definition
if registry_marker in content and "DifferentialSharpeWithPressure" not in content:
    content = content.replace(registry_marker, new_classes + registry_marker)
    print("Patch 1: new reward classes inserted")
else:
    print("Patch 1: SKIP (already present or marker missing)")

# --- 2. Register them in REWARD_REGISTRY ---
old_reg_end = '''    "regime_adapted":        RegimeAdaptedReward,
}'''

new_reg_end = '''    "regime_adapted":        RegimeAdaptedReward,
    "differential_sharpe_with_pressure": DifferentialSharpeWithPressure,
    "raw_return_with_pressure":          RawReturnWithPressure,
}'''

if old_reg_end in content:
    content = content.replace(old_reg_end, new_reg_end)
    print("Patch 2: registry entries added")
else:
    print("Patch 2: SKIP (already present or pattern missing)")

path.write_text(content, encoding="utf-8")

# Verify
try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("rewards.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")

# Smoke import
import sys
sys.path.insert(0, r"C:\Aurum_Neural_Edge")
import importlib
import aria.agents.rewards as r
importlib.reload(r)
print(f"\nRegistered rewards now: {r.list_rewards()}")