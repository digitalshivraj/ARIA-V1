"""
Phase 5.8.2.5 - Add asymmetric MAE penalty reward.

The Phase 5.8.2 verdict showed bigger MLP produces signal (54.6% win rate)
but suffers catastrophic seed blowups (s1 f1: -6.25 Sharpe). The bigger
MLP doubles down on losing positions because the reward signal does not
fear deep drawdowns.

This reward adds an EXPONENTIAL penalty proportional to unrealized loss:
    penalty = mae_coef * (exp(loss_pct * k) - 1)
where loss_pct = max(0, (balance - equity) / balance).

The penalty is asymmetric: zero when equity >= balance (no fear of profits),
exponentially growing when equity < balance.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\agents\rewards.py")
content = path.read_text(encoding="utf-8")

new_class = '''
# ----------------------------------------------------------------------
# Asymmetric MAE Penalty (Phase 5.8.2.5)
# ----------------------------------------------------------------------
# Diagnosis (Phase 5.8.2 verdict): bigger MLP + frame stacking produces
# signal (54.6% win rate, highest yet) but suffers catastrophic seed
# blowups (one cell hit -6.25 Sharpe by doubling down on losers).
#
# Fix: add an EXPONENTIAL penalty proportional to unrealized loss.
# The penalty teaches the agent to fear deep drawdowns more than it
# values comparable profits - exactly the asymmetric risk preference
# real traders develop.


class DifferentialSharpeWithPressureAndMAE(RewardFunction):
    """
    Differential Sharpe + per-action trade-pressure bonus + asymmetric
    MAE (Maximum Adverse Excursion) penalty.

    Per-step reward = base_sharpe + pressure_bonus - mae_penalty
        base_sharpe:    standard differential Sharpe (Moody & Saffell 1999)
        pressure_bonus: 0.002 per non-HOLD action (anti-collapse)
        mae_penalty:    mae_coef * (exp(loss_pct * mae_curvature) - 1)
                        where loss_pct = max(0, (balance - equity) / balance)
    """
    name = "differential_sharpe_pressure_mae"

    def __init__(self, eta: float = 0.01, pressure: float = 0.002,
                 mae_coef: float = 0.05, mae_curvature: float = 20.0):
        self.eta = eta
        self.pressure = pressure
        self.mae_coef = mae_coef
        self.mae_curvature = mae_curvature
        self.A = 0.0
        self.B = 0.0
        self.initialised = False

    def reset(self):
        self.A = 0.0
        self.B = 0.0
        self.initialised = False

    def compute(self, ctx: "RewardContext") -> float:
        # Differential Sharpe core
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

        # Trade-pressure bonus (anti-collapse)
        bonus = self.pressure if ctx.action != 0 else 0.0

        # Asymmetric MAE penalty
        loss_pct = max(0.0, (ctx.balance - ctx.equity) / ctx.balance) \\
                   if ctx.balance > 0 else 0.0
        import math
        penalty = self.mae_coef * (math.exp(loss_pct * self.mae_curvature) - 1.0)

        return base + bonus - penalty


'''

# Insert before REWARD_REGISTRY
marker = "REWARD_REGISTRY = {"
if marker in content and "DifferentialSharpeWithPressureAndMAE" not in content:
    content = content.replace(marker, new_class + marker)
    print("Patch 1: class inserted")
else:
    print("Patch 1: SKIP")

# Add registry entry
old_reg = '''    "raw_return_with_pressure":          RawReturnWithPressure,
}'''
new_reg = '''    "raw_return_with_pressure":          RawReturnWithPressure,
    "differential_sharpe_pressure_mae":  DifferentialSharpeWithPressureAndMAE,
}'''
if old_reg in content:
    content = content.replace(old_reg, new_reg)
    print("Patch 2: registry entry added")
else:
    print("Patch 2: SKIP")

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("rewards.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")

# Confirm registration
import sys
sys.path.insert(0, r"C:\Aurum_Neural_Edge")
import importlib
import aria.agents.rewards as r
importlib.reload(r)
print(f"\nRegistered rewards: {r.list_rewards()}")