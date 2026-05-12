"""
ARIA V1 - Baseline Strategies
Four reference strategies that share the PPO-compatible predict() interface.
Per ARIA_PHILOSOPHY.md Principle 4: any trained agent must beat ALL of these
before we can claim it has an edge.
"""
import numpy as np


# Observation layout reminder (built by ARIATradingEnv._get_obs):
#   [0:20]  -> 20 features
#   [20:23] -> regime one-hot [TREND, RANGE, VOLATILE]
# We rely on positional index, not column names, because obs is a numpy array.

# Indices we need from the feature row (must match aria/feature_engine.py order)
IDX_EMA_CROSS = 6   # m15_ema_cross (ema20 - ema50)
IDX_CLOSE = 8       # m15_close


class BaseAgent:
    """Minimal interface compatible with stable_baselines3 PPO."""
    name = "base"

    def predict(self, obs, deterministic=True):
        raise NotImplementedError

    def reset(self):
        """Optional - some agents are stateful."""
        pass


# ----------------------------------------------------------------------
class DoNothingAgent(BaseAgent):
    """Always HOLD. The absolute floor."""
    name = "do_nothing"

    def predict(self, obs, deterministic=True):
        return 0, None


# ----------------------------------------------------------------------
class RandomAgent(BaseAgent):
    """Uniform random over HOLD / BUY / SELL."""
    name = "random"

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, deterministic=True):
        return int(self.rng.integers(0, 3)), None

    def reset(self):
        pass


# ----------------------------------------------------------------------
class BuyAndHoldAgent(BaseAgent):
    """BUY once at first step, then HOLD forever."""
    name = "buy_and_hold"

    def __init__(self):
        self._bought = False

    def predict(self, obs, deterministic=True):
        if not self._bought:
            self._bought = True
            return 1, None
        return 0, None

    def reset(self):
        self._bought = False


# ----------------------------------------------------------------------
class MACrossoverAgent(BaseAgent):
    """
    Classic EMA20/EMA50 crossover (long-only and long/short variants).

    The env already exposes m15_ema_cross = ema20 - ema50 in observation[6].
    Signal:
        cross > 0 and previously <= 0  -> bullish flip -> BUY (flat or short)
        cross < 0 and previously >= 0  -> bearish flip -> SELL (flat or long)
        otherwise                      -> HOLD
    """
    name = "ma_crossover"

    def __init__(self, allow_short=True):
        self.allow_short = allow_short
        self._prev_cross = None

    def predict(self, obs, deterministic=True):
        cross = float(obs[IDX_EMA_CROSS])

        if self._prev_cross is None:
            self._prev_cross = cross
            return 0, None

        action = 0  # HOLD
        if cross > 0 and self._prev_cross <= 0:
            action = 1  # BUY
        elif cross < 0 and self._prev_cross >= 0:
            action = 2 if self.allow_short else 0  # SELL or HOLD

        self._prev_cross = cross
        return action, None

    def reset(self):
        self._prev_cross = None


# ----------------------------------------------------------------------
def get_all_baselines(seed=42):
    """Convenience factory."""
    return {
        "do_nothing":   DoNothingAgent(),
        "random":       RandomAgent(seed=seed),
        "buy_and_hold": BuyAndHoldAgent(),
        "ma_crossover": MACrossoverAgent(allow_short=True),
    }
