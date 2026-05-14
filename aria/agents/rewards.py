"""
ARIA V1 - Pluggable Reward Functions

Per ARIA_PHASE5_DESIGN.md Phase 5.6: we will not patch a single reward
function reactively. We will test 7 formulations head-to-head under
identical conditions and let the data choose.

Interface:
    class RewardFunction:
        def reset(self): ...
        def compute(self, ctx: RewardContext) -> float: ...

RewardContext is a dataclass passed by the env on every step containing
everything a reward function could need. New reward functions just read
the fields they care about.

Per ARIA_PHILOSOPHY.md Principle 4: every reward function must be
testable in isolation. Hence the pure-function shape.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ----------------------------------------------------------------------
@dataclass
class RewardContext:
    """Everything a reward function might want to see on a step."""
    # Action
    action: int                    # 0 HOLD, 1 BUY, 2 SELL
    position: int                  # -1 short, 0 flat, 1 long

    # PnL on this step
    trade_pnl: float               # realised PnL if a trade closed this step, else 0
    step_return: float             # (equity - initial) / initial
    bar_return: float              # (equity_now - equity_prev) / equity_prev

    # Equity
    equity: float
    balance: float
    initial_balance: float

    # Recent returns (last N bars). Owned by the env, copied not referenced.
    recent_returns: np.ndarray

    # Regime label at this bar
    regime: Optional[str]

    # Step bookkeeping
    current_step: int
    bars_in_position: int          # 0 if flat, else how long current position held

    # Trade just closed?
    trade_closed: bool


# ----------------------------------------------------------------------
class RewardFunction:
    """Abstract base. Subclasses override compute()."""
    name: str = "base"

    def reset(self):
        """Called at env.reset(). Use for stateful rewards (e.g. running variance)."""
        pass

    def compute(self, ctx: RewardContext) -> float:
        raise NotImplementedError


# ----------------------------------------------------------------------
# Reward 1 - Raw return per bar
# ----------------------------------------------------------------------
class RawReturnReward(RewardFunction):
    """Plain bar return. Simplest possible baseline."""
    name = "raw_return"

    def compute(self, ctx: RewardContext) -> float:
        return float(ctx.bar_return)


# ----------------------------------------------------------------------
# Reward 2 - Differential Sharpe Ratio (Moody & Saffell, 1998)
# Industry standard for online RL reward in trading.
# ----------------------------------------------------------------------
class DifferentialSharpeReward(RewardFunction):
    """
    Online incremental Sharpe ratio.
    Maintains exponentially weighted mean A and squared mean B.
    Reward = (B * dA - 0.5 * A * dB) / (B - A^2)^(3/2)
    """
    name = "differential_sharpe"

    def __init__(self, eta: float = 0.01):
        self.eta = eta
        self.A = 0.0   # EW mean of returns
        self.B = 0.0   # EW mean of squared returns
        self.initialised = False

    def reset(self):
        self.A = 0.0
        self.B = 0.0
        self.initialised = False

    def compute(self, ctx: RewardContext) -> float:
        r = float(ctx.bar_return)
        if not self.initialised:
            self.A = r
            self.B = r * r
            self.initialised = True
            return 0.0

        dA = r - self.A
        dB = r * r - self.B
        denom = (self.B - self.A * self.A)
        denom = denom ** 1.5 if denom > 1e-12 else 1e-12
        dsr = (self.B * dA - 0.5 * self.A * dB) / denom

        # Update EW estimates
        self.A = self.A + self.eta * dA
        self.B = self.B + self.eta * dB

        # Clip to sane range; raw DSR can explode early on
        return float(np.clip(dsr, -10.0, 10.0))


# ----------------------------------------------------------------------
# Reward 3 - Sortino-style (penalise only downside)
# ----------------------------------------------------------------------
class SortinoReward(RewardFunction):
    """
    Sharpe-of-recent-window but using downside deviation only.
    Rewards consistent upside without penalising upside volatility.
    """
    name = "sortino_rolling"

    def __init__(self, window: int = 100):
        self.window = window

    def compute(self, ctx: RewardContext) -> float:
        r = ctx.recent_returns
        if r.size < 10:
            return float(ctx.bar_return)
        recent = r[-self.window:] if r.size > self.window else r
        mu = float(np.mean(recent))
        downside = recent[recent < 0]
        if downside.size < 2:
            return 0.0
        dd = float(np.std(downside, ddof=1))
        if dd < 1e-12:
            return 0.0
        return float(mu / dd)


# ----------------------------------------------------------------------
# Reward 4 - Risk-adjusted return (return / rolling volatility)
# ----------------------------------------------------------------------
class RiskAdjustedReturnReward(RewardFunction):
    """bar_return / rolling_std(returns). Standard risk normalisation."""
    name = "risk_adjusted"

    def __init__(self, window: int = 50):
        self.window = window

    def compute(self, ctx: RewardContext) -> float:
        r = ctx.recent_returns
        if r.size < 10:
            return float(ctx.bar_return)
        recent = r[-self.window:] if r.size > self.window else r
        sd = float(np.std(recent, ddof=1))
        if sd < 1e-12:
            return float(ctx.bar_return)
        return float(ctx.bar_return / sd)


# ----------------------------------------------------------------------
# Reward 5 - Asymmetric loss (2x penalty for losses)
# ----------------------------------------------------------------------
class AsymmetricLossReward(RewardFunction):
    """
    Standard return on gains, doubled penalty on losses.
    Behavioural finance: real traders treat $1 lost as worse than $1 gained.
    """
    name = "asymmetric_loss"

    def __init__(self, loss_multiplier: float = 2.0):
        self.loss_multiplier = loss_multiplier

    def compute(self, ctx: RewardContext) -> float:
        r = float(ctx.bar_return)
        if r < 0:
            return r * self.loss_multiplier
        return r


# ----------------------------------------------------------------------
# Reward 6 - Holding-time-penalised return
# ----------------------------------------------------------------------
class HoldingTimePenaltyReward(RewardFunction):
    """
    Encourages decisive action: positions held too long incur a small
    drag. Trades that turn over quickly are rewarded.
    """
    name = "holding_time_penalty"

    def __init__(self, target_bars: int = 16, penalty_per_extra_bar: float = 1e-5):
        self.target_bars = target_bars
        self.penalty = penalty_per_extra_bar

    def compute(self, ctx: RewardContext) -> float:
        r = float(ctx.bar_return)
        if ctx.position != 0:
            over = max(0, ctx.bars_in_position - self.target_bars)
            r -= over * self.penalty
        return r


# ----------------------------------------------------------------------
# Reward 7 - Regime-adapted reward
# ----------------------------------------------------------------------
class RegimeAdaptedReward(RewardFunction):
    """
    Different per-regime weighting. Idea:
      - In TREND   : reward trend-following (bigger bar_return weight)
      - In RANGE   : penalise overtrading more heavily
      - In VOLATILE: down-weight rewards (high noise, low signal)
    """
    name = "regime_adapted"

    REGIME_SCALE = {"TREND": 1.5, "RANGE": 1.0, "VOLATILE": 0.6}

    def compute(self, ctx: RewardContext) -> float:
        scale = self.REGIME_SCALE.get(ctx.regime or "", 1.0)
        return float(ctx.bar_return * scale)


# ----------------------------------------------------------------------
# Registry - lets the experiment runner instantiate by name
# ----------------------------------------------------------------------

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

    def compute(self, ctx: "RewardContext") -> float:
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

    def compute(self, ctx: "RewardContext") -> float:
        bonus = self.pressure if ctx.action != 0 else 0.0
        return ctx.step_return + bonus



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
        loss_pct = max(0.0, (ctx.balance - ctx.equity) / ctx.balance) \
                   if ctx.balance > 0 else 0.0
        import math
        penalty = self.mae_coef * (math.exp(loss_pct * self.mae_curvature) - 1.0)

        return base + bonus - penalty


REWARD_REGISTRY = {
    "raw_return":            RawReturnReward,
    "differential_sharpe":   DifferentialSharpeReward,
    "sortino_rolling":       SortinoReward,
    "risk_adjusted":         RiskAdjustedReturnReward,
    "asymmetric_loss":       AsymmetricLossReward,
    "holding_time_penalty":  HoldingTimePenaltyReward,
    "regime_adapted":        RegimeAdaptedReward,
    "differential_sharpe_with_pressure": DifferentialSharpeWithPressure,
    "raw_return_with_pressure":          RawReturnWithPressure,
    "differential_sharpe_pressure_mae":  DifferentialSharpeWithPressureAndMAE,
}


def build_reward(name: str, **kwargs) -> RewardFunction:
    """Factory used by the experiment runner."""
    if name not in REWARD_REGISTRY:
        raise ValueError(f"Unknown reward function: {name}. "
                         f"Available: {list(REWARD_REGISTRY)}")
    return REWARD_REGISTRY[name](**kwargs)


def list_rewards() -> List[str]:
    return list(REWARD_REGISTRY.keys())
