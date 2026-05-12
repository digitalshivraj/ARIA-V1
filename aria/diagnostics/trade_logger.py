"""
ARIA V1 - Trade Logger
SQLite-based audit trail for every action and every trade.
Per ARIA_PHILOSOPHY.md Principle 1 (Truth Over Comfort): we log everything,
so we can never lie to ourselves about what the agent actually did.
"""

import sqlite3
from pathlib import Path
from datetime import datetime
from typing import Optional


class TradeLogger:
    """
    Records every environment step and every completed trade.

    Two tables:
      - actions: one row per environment step (full action history)
      - trades:  one row per completed round-trip trade
    """

    SCHEMA_ACTIONS = """
    CREATE TABLE IF NOT EXISTS actions (
        run_id          TEXT NOT NULL,
        step            INTEGER NOT NULL,
        bar_time        TEXT,
        action          INTEGER NOT NULL,
        action_name     TEXT NOT NULL,
        regime          TEXT,
        price           REAL,
        position        INTEGER,
        balance         REAL,
        equity          REAL,
        reward          REAL,
        PRIMARY KEY (run_id, step)
    );
    """

    SCHEMA_TRADES = """
    CREATE TABLE IF NOT EXISTS trades (
        trade_id            INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id              TEXT NOT NULL,
        entry_step          INTEGER,
        exit_step           INTEGER,
        entry_time          TEXT,
        exit_time           TEXT,
        direction           TEXT,
        entry_price         REAL,
        exit_price          REAL,
        size                REAL,
        gross_pnl           REAL,
        commission          REAL,
        slippage_cost       REAL,
        net_pnl             REAL,
        entry_regime        TEXT,
        exit_regime         TEXT,
        holding_bars        INTEGER,
        mae                 REAL,
        mfe                 REAL,
        exit_reason         TEXT
    );
    """

    SCHEMA_RUNS = """
    CREATE TABLE IF NOT EXISTS runs (
        run_id          TEXT PRIMARY KEY,
        started_at      TEXT,
        ended_at        TEXT,
        notes           TEXT,
        agent_name      TEXT,
        data_start      TEXT,
        data_end        TEXT,
        n_bars          INTEGER,
        final_balance   REAL,
        total_return    REAL,
        sharpe          REAL,
        max_drawdown    REAL,
        total_trades    INTEGER
    );
    """

    def __init__(self, db_path: Path, run_id: Optional[str] = None,
                 agent_name: str = "unknown", notes: str = ""):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.agent_name = agent_name
        self.notes = notes

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()
        self._open_run()

        # In-flight trade state
        self._open_trade = None
        self._action_buffer = []
        self._batch_size = 1000

    def _init_schema(self):
        with self.conn:
            self.conn.execute(self.SCHEMA_ACTIONS)
            self.conn.execute(self.SCHEMA_TRADES)
            self.conn.execute(self.SCHEMA_RUNS)

    def _open_run(self):
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, started_at, agent_name, notes) "
                "VALUES (?, ?, ?, ?)",
                (self.run_id, datetime.now().isoformat(), self.agent_name, self.notes)
            )

    # ------------------------------------------------------------------
    # Action logging (every environment step)
    # ------------------------------------------------------------------
    ACTION_NAMES = {0: "HOLD", 1: "BUY", 2: "SELL"}

    def log_action(self, step, bar_time, action, regime, price,
                   position, balance, equity, reward):
        self._action_buffer.append((
            self.run_id,
            int(step),
            str(bar_time) if bar_time is not None else None,
            int(action),
            self.ACTION_NAMES.get(int(action), "UNKNOWN"),
            str(regime) if regime is not None else None,
            float(price),
            int(position),
            float(balance),
            float(equity),
            float(reward),
        ))
        if len(self._action_buffer) >= self._batch_size:
            self._flush_actions()

    def _flush_actions(self):
        if not self._action_buffer:
            return
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO actions "
                "(run_id, step, bar_time, action, action_name, regime, "
                "price, position, balance, equity, reward) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                self._action_buffer
            )
        self._action_buffer.clear()

    # ------------------------------------------------------------------
    # Trade logging (open/close round-trip)
    # ------------------------------------------------------------------
    def open_trade(self, step, bar_time, direction, price, size, regime):
        self._open_trade = {
            "entry_step": int(step),
            "entry_time": str(bar_time) if bar_time is not None else None,
            "direction": direction,
            "entry_price": float(price),
            "size": float(size),
            "entry_regime": str(regime) if regime is not None else None,
            "mae": 0.0,
            "mfe": 0.0,
        }

    def update_open_trade(self, current_price):
        """Update MAE (max adverse excursion) and MFE (max favorable excursion)."""
        if self._open_trade is None:
            return
        entry = self._open_trade["entry_price"]
        direction = self._open_trade["direction"]
        if direction == "long":
            move = current_price - entry
        else:
            move = entry - current_price
        if move < self._open_trade["mae"]:
            self._open_trade["mae"] = move
        if move > self._open_trade["mfe"]:
            self._open_trade["mfe"] = move

    def close_trade(self, step, bar_time, exit_price, gross_pnl,
                    commission, slippage_cost, exit_regime, exit_reason="signal"):
        if self._open_trade is None:
            return
        t = self._open_trade
        net_pnl = float(gross_pnl) - float(commission) - float(slippage_cost)
        holding = int(step) - t["entry_step"]
        with self.conn:
            self.conn.execute(
                "INSERT INTO trades "
                "(run_id, entry_step, exit_step, entry_time, exit_time, "
                "direction, entry_price, exit_price, size, gross_pnl, "
                "commission, slippage_cost, net_pnl, entry_regime, exit_regime, "
                "holding_bars, mae, mfe, exit_reason) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    self.run_id,
                    t["entry_step"], int(step),
                    t["entry_time"], str(bar_time) if bar_time is not None else None,
                    t["direction"],
                    t["entry_price"], float(exit_price),
                    t["size"],
                    float(gross_pnl), float(commission), float(slippage_cost),
                    net_pnl,
                    t["entry_regime"], str(exit_regime) if exit_regime is not None else None,
                    holding, float(t["mae"]), float(t["mfe"]),
                    str(exit_reason),
                )
            )
        self._open_trade = None

    # ------------------------------------------------------------------
    # Force-close an open trade (used at end of run)
    # ------------------------------------------------------------------
    def force_close_open_trade(self, step, bar_time, exit_price,
                               gross_pnl, commission, slippage_cost,
                               exit_regime, exit_reason="run_ended"):
        """If a trade is still open at end of run, close it for accounting."""
        if self._open_trade is None:
            return False
        self.close_trade(step, bar_time, exit_price, gross_pnl,
                         commission, slippage_cost, exit_regime, exit_reason)
        return True

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------
    def close_run(self, final_balance=None, total_return=None,
                  sharpe=None, max_drawdown=None, total_trades=None,
                  data_start=None, data_end=None, n_bars=None):
        self._flush_actions()
        with self.conn:
            self.conn.execute(
                "UPDATE runs SET ended_at=?, final_balance=?, total_return=?, "
                "sharpe=?, max_drawdown=?, total_trades=?, "
                "data_start=?, data_end=?, n_bars=? "
                "WHERE run_id=?",
                (datetime.now().isoformat(),
                 final_balance, total_return, sharpe, max_drawdown, total_trades,
                 str(data_start) if data_start is not None else None,
                 str(data_end) if data_end is not None else None,
                 n_bars,
                 self.run_id)
            )
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self.close_run()
        except Exception:
            pass
