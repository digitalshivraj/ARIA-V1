"""
ARIA V1 - Custom RL Trading Environment (with optional diagnostic logging)

Per ARIA_PHILOSOPHY.md Principle 5 (Realistic Simulation): this env models
spread, slippage, and commission on every trade. Per Principle 1 (Truth Over
Comfort): when a TradeLogger is attached, every step and every trade are
recorded so we can never deceive ourselves about agent behaviour.
"""
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

SPREAD_POINTS = 0.30
COMMISSION_PER_LOT = 3.50
SLIPPAGE_POINTS = 0.10
POINT_VALUE = 0.01
LOT_SIZE = 0.01
INITIAL_BALANCE = 10000.0

ACTION_HOLD = 0
ACTION_BUY  = 1
ACTION_SELL = 2


class ARIATradingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, features, regime_labels, logger=None):
        super().__init__()
        self.features = features.reset_index(drop=False)
        # Keep original index (timestamps) for logging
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

        n_obs = len(self.features.columns) + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 50
        self.balance = INITIAL_BALANCE
        self.equity = INITIAL_BALANCE
        self.position = 0
        self.entry_price = 0.0
        self.trade_count = 0
        self.returns = []
        return self._get_obs(), {}

    def _get_obs(self):
        row = self.features.iloc[self.current_step].values.astype(np.float32)
        regime = self.regime_labels.iloc[self.current_step]
        regime_onehot = np.array([
            1.0 if regime == "TREND" else 0.0,
            1.0 if regime == "RANGE" else 0.0,
            1.0 if regime == "VOLATILE" else 0.0
        ], dtype=np.float32)
        obs = np.concatenate([row, regime_onehot])
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def _get_price(self):
        return float(self.features.iloc[self.current_step]["m15_close"])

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
    # Costs split for transparent logging
    # ------------------------------------------------------------------
    def _commission(self):
        # Commission per round-trip (both sides)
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
        reward = 0.0
        trade_pnl = 0.0

        # --- update MAE/MFE on open trade ---
        if self.logger is not None and self.position != 0:
            self.logger.update_open_trade(price)

        # --- close existing position if action conflicts ---
        if self.position == 1 and action == ACTION_SELL:
            gross = self._calculate_pnl(price)
            trade_pnl = gross - self._open_cost()
            self.balance += trade_pnl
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
            self.trade_count += 1
            if self.logger is not None:
                self.logger.open_trade(
                    self.current_step, bar_time, "long",
                    price, LOT_SIZE, regime
                )
        elif action == ACTION_SELL and self.position == 0:
            self.position = -1
            self.entry_price = price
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
        self.equity = self.balance + unrealized

        step_return = (self.equity - INITIAL_BALANCE) / INITIAL_BALANCE
        self.returns.append(step_return)

        if len(self.returns) >= 100:
            recent = np.array(self.returns[-100:])
            sharpe = np.mean(recent) / (np.std(recent) + 1e-8)
            reward = float(sharpe)
        else:
            reward = float(step_return)

        # Hold penalty - discourage passive behaviour
        if action == 0 and self.position == 0:
            reward -= 0.0001

        # Reward for closing a profitable trade
        if trade_pnl > 0:
            reward += 0.01
        elif trade_pnl < 0:
            reward -= 0.005

        if self.equity < INITIAL_BALANCE * 0.85:
            reward -= 1.0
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
        }
        return self._get_obs(), reward, done, False, info

    def render(self, mode="human"):
        print(f"Step: {self.current_step} | Balance: {self.balance:.2f} | "
              f"Position: {self.position}")
