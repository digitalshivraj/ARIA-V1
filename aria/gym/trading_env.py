"""
ARIA V1 - Custom RL Trading Environment

Per ARIA_PHILOSOPHY.md:
  - Principle 1 (Truth Over Comfort): optional TradeLogger records every
    action and every trade.
  - Principle 4 (Statistical Significance): reward functions are
    pluggable so we can fairly compare 7 formulations head-to-head.
  - Principle 5 (Realistic Simulation): spread, slippage, commission
    are modelled on every trade.

Usage:
    # Backwards-compatible default behaviour
    env = ARIATradingEnv(features, labels)

    # Custom reward
    from aria.agents.rewards import build_reward
    env = ARIATradingEnv(features, labels,
                         reward_fn=build_reward("differential_sharpe"))

    # With logging
    env = ARIATradingEnv(features, labels, logger=L,
                         reward_fn=build_reward("differential_sharpe"))
"""
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from aria.agents.rewards import RewardContext, RewardFunction, RawReturnReward


SPREAD_POINTS = 0.30
COMMISSION_PER_LOT = 3.50
SLIPPAGE_POINTS = 0.10
POINT_VALUE = 0.01
LOT_SIZE = 0.01
INITIAL_BALANCE = 10000.0

ACTION_HOLD = 0
ACTION_BUY  = 1
ACTION_SELL = 2

# Default heuristic shaping kept for backwards compatibility.
# Only applied when reward_fn=RawReturnReward (the default).
HOLD_PENALTY      = -0.0001    # when flat and HOLD
TRADE_WIN_BONUS   = +0.01      # when a closed trade was profitable
TRADE_LOSS_BONUS  = -0.005     # when a closed trade was unprofitable
DRAWDOWN_PENALTY  = -1.0       # one-shot at terminal drawdown


class ARIATradingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, features, regime_labels, logger=None,
                 reward_fn: RewardFunction = None,
                 price_col: str = None,
                 n_stack: int = 1):
        super().__init__()

        # Pluggable reward (default = raw return + legacy shaping)
        self.reward_fn = reward_fn if reward_fn is not None else RawReturnReward()
        self._use_legacy_shaping = isinstance(self.reward_fn, RawReturnReward)

        self.features = features.reset_index(drop=False)
        # Auto-detect price column if not provided
        if price_col is None:
            for cand in ('m15_close', 'h1_close', 'close', 'Close'):
                if cand in features.columns:
                    price_col = cand
                    break
            if price_col is None:
                raise ValueError(
                    f'No price column found. Tried: m15_close, h1_close, close. '
                    f'Available: {list(features.columns)[:10]}...'
                )
        self.price_col = price_col
        if "Datetime" in self.features.columns:
            self._times = self.features["Datetime"]
            self.features = self.features.drop(columns=["Datetime"])
        elif "index" in self.features.columns:
            self._times = self.features["index"]
            self.features = self.features.drop(columns=["index"])
        else:
            self._times = pd.Series([None] * len(self.features))

        self.regime_labels = regime_labels.reset_index(drop=True)
        self.n_steps = len(self.features)
        self.logger = logger

        self._single_obs_dim = len(self.features.columns) + 3
        self.n_stack = int(n_stack)
        if self.n_stack < 1:
            raise ValueError(f"n_stack must be >= 1, got {n_stack}")
        n_obs = self._single_obs_dim * self.n_stack
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        # Frame buffer (initialized in reset)
        from collections import deque
        self._frame_buffer = deque(maxlen=self.n_stack)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Clear frame stack buffer on every reset
        if hasattr(self, "_frame_buffer"):
            self._frame_buffer.clear()
        self.current_step = 50
        self.balance = INITIAL_BALANCE
        self.equity = INITIAL_BALANCE
        self.prev_equity = INITIAL_BALANCE
        self.position = 0
        self.entry_price = 0.0
        self.entry_step = 0
        self.trade_count = 0
        self.returns = []
        self.reward_fn.reset()
        return self._get_obs(), {}

    def _get_single_obs(self):
        """Return a single observation frame (without stacking)."""
        row = self.features.iloc[self.current_step].values.astype(np.float32)
        regime = self.regime_labels.iloc[self.current_step]
        regime_onehot = np.array([
            1.0 if regime == "TREND" else 0.0,
            1.0 if regime == "RANGE" else 0.0,
            1.0 if regime == "VOLATILE" else 0.0
        ], dtype=np.float32)
        obs = np.concatenate([row, regime_onehot])
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def _get_obs(self):
        """Return the stacked observation (last n_stack single frames)."""
        single = self._get_single_obs()
        self._frame_buffer.append(single)
        # If buffer not yet full (cold start), pad by repeating the latest frame
        while len(self._frame_buffer) < self.n_stack:
            self._frame_buffer.append(single)
        return np.concatenate(list(self._frame_buffer)).astype(np.float32)

    def _get_price(self):
        return float(self.features.iloc[self.current_step][self.price_col])

    def _get_time(self):
        try:
            return self._times.iloc[self.current_step]
        except Exception:
            return None

    def _get_regime(self):
        try:
            return self.regime_labels.iloc[self.current_step]
        except Exception:
            return None

    # ------------------------------------------------------------------
    def _commission(self):
        return COMMISSION_PER_LOT * LOT_SIZE * 2

    def _slippage_cost(self):
        return (SPREAD_POINTS + SLIPPAGE_POINTS) * POINT_VALUE * (LOT_SIZE / 0.01)

    def _open_cost(self):
        return self._commission() + self._slippage_cost()

    def _calculate_pnl(self, close_price):
        if self.position == 1:
            return (close_price - self.entry_price) * LOT_SIZE * 100
        elif self.position == -1:
            return (self.entry_price - close_price) * LOT_SIZE * 100
        return 0.0

    # ------------------------------------------------------------------
    def step(self, action):
        price = self._get_price()
        bar_time = self._get_time()
        regime = self._get_regime()
        trade_pnl = 0.0
        trade_closed = False

        # --- update MAE/MFE on open trade ---
        if self.logger is not None and self.position != 0:
            self.logger.update_open_trade(price)

        # --- close existing position if action conflicts ---
        if self.position == 1 and action == ACTION_SELL:
            gross = self._calculate_pnl(price)
            trade_pnl = gross - self._open_cost()
            self.balance += trade_pnl
            trade_closed = True
            if self.logger is not None:
                self.logger.close_trade(
                    self.current_step, bar_time, price,
                    gross, self._commission(), self._slippage_cost(),
                    regime, exit_reason="signal_flip"
                )
            self.position = 0

        elif self.position == -1 and action == ACTION_BUY:
            gross = self._calculate_pnl(price)
            trade_pnl = gross - self._open_cost()
            self.balance += trade_pnl
            trade_closed = True
            if self.logger is not None:
                self.logger.close_trade(
                    self.current_step, bar_time, price,
                    gross, self._commission(), self._slippage_cost(),
                    regime, exit_reason="signal_flip"
                )
            self.position = 0

        # --- open new position ---
        if action == ACTION_BUY and self.position == 0:
            self.position = 1
            self.entry_price = price
            self.entry_step = self.current_step
            self.trade_count += 1
            if self.logger is not None:
                self.logger.open_trade(
                    self.current_step, bar_time, "long",
                    price, LOT_SIZE, regime
                )
        elif action == ACTION_SELL and self.position == 0:
            self.position = -1
            self.entry_price = price
            self.entry_step = self.current_step
            self.trade_count += 1
            if self.logger is not None:
                self.logger.open_trade(
                    self.current_step, bar_time, "short",
                    price, LOT_SIZE, regime
                )

        # --- step forward ---
        self.current_step += 1
        done = self.current_step >= self.n_steps - 1

        new_price = self._get_price() if not done else price
        unrealized = self._calculate_pnl(new_price)
        new_equity = self.balance + unrealized
        bar_return = (new_equity - self.prev_equity) / self.prev_equity \
                     if self.prev_equity > 0 else 0.0
        self.prev_equity = new_equity
        self.equity = new_equity

        step_return = (self.equity - INITIAL_BALANCE) / INITIAL_BALANCE
        self.returns.append(step_return)

        bars_in_pos = (self.current_step - self.entry_step) if self.position != 0 else 0

        # --- compute reward via pluggable function ---
        ctx = RewardContext(
            action=int(action),
            position=int(self.position),
            trade_pnl=float(trade_pnl),
            step_return=float(step_return),
            bar_return=float(bar_return),
            equity=float(self.equity),
            balance=float(self.balance),
            initial_balance=float(INITIAL_BALANCE),
            recent_returns=np.array(self.returns[-200:], dtype=float),
            regime=regime,
            current_step=int(self.current_step),
            bars_in_position=int(bars_in_pos),
            trade_closed=bool(trade_closed),
        )
        reward = float(self.reward_fn.compute(ctx))

        # --- legacy shaping (only when using RawReturnReward default) ---
        if self._use_legacy_shaping:
            if action == ACTION_HOLD and self.position == 0:
                reward += HOLD_PENALTY
            if trade_closed:
                if trade_pnl > 0:
                    reward += TRADE_WIN_BONUS
                elif trade_pnl < 0:
                    reward += TRADE_LOSS_BONUS

        # --- terminal drawdown kill ---
        if self.equity < INITIAL_BALANCE * 0.85:
            reward += DRAWDOWN_PENALTY
            done = True

        # --- force-close any open trade at end of run ---
        if done and self.position != 0:
            close_price = new_price
            gross = self._calculate_pnl(close_price)
            if self.logger is not None:
                self.logger.force_close_open_trade(
                    self.current_step, bar_time, close_price,
                    gross, self._commission(), self._slippage_cost(),
                    regime, exit_reason="run_ended"
                )
            self.balance += gross - self._open_cost()
            self.position = 0

        # --- log this step ---
        if self.logger is not None:
            self.logger.log_action(
                step=self.current_step - 1,
                bar_time=bar_time,
                action=int(action),
                regime=regime,
                price=float(price),
                position=int(self.position),
                balance=float(self.balance),
                equity=float(self.equity),
                reward=float(reward),
            )

        info = {
            "balance": self.balance,
            "equity": self.equity,
            "position": self.position,
            "trade_count": self.trade_count,
            "step": self.current_step,
            "regime": regime,
            "reward_fn": self.reward_fn.name,
        }
        return self._get_obs(), reward, done, False, info

    def render(self, mode="human"):
        print(f"Step: {self.current_step} | Balance: {self.balance:.2f} | "
              f"Position: {self.position} | Reward fn: {self.reward_fn.name}")
