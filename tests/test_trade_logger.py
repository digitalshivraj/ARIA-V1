"""
Smoke test for TradeLogger.
Verifies actions, trades, and run summary all write correctly.
"""
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")
from aria.diagnostics.trade_logger import TradeLogger

DB_PATH = Path(r"C:\Aurum_Neural_Edge\tests\_test_logger.db")
if DB_PATH.exists():
    DB_PATH.unlink()

logger = TradeLogger(DB_PATH, agent_name="smoke_test", notes="logger smoke test")

# Simulate 3 trades with action logging in between
prices = [2000.0, 2005.0, 2010.0, 2008.0, 2002.0, 1998.0, 1995.0, 2001.0]
balance = 10000.0

# Bar 0: HOLD
logger.log_action(0, "2024-01-01 00:00", 0, "TREND", prices[0], 0, balance, balance, 0.0)

# Bar 1: BUY (open long)
logger.log_action(1, "2024-01-01 00:15", 1, "TREND", prices[1], 1, balance, balance, 0.01)
logger.open_trade(1, "2024-01-01 00:15", "long", prices[1], 0.01, "TREND")

# Bar 2: HOLD - track MAE/MFE
logger.update_open_trade(prices[2])
logger.log_action(2, "2024-01-01 00:30", 0, "TREND", prices[2], 1, balance, balance + 5.0, 0.005)

# Bar 3: HOLD - drawdown
logger.update_open_trade(prices[3])
logger.log_action(3, "2024-01-01 00:45", 0, "TREND", prices[3], 1, balance, balance + 3.0, -0.002)

# Bar 4: SELL (close long, profit)
exit_price = prices[4]
gross = (exit_price - 2005.0) * 0.01 * 100  # = -3.0 (loss)
logger.close_trade(4, "2024-01-01 01:00", exit_price, gross, 0.07, 0.04, "RANGE", "signal")
balance += gross - 0.07 - 0.04
logger.log_action(4, "2024-01-01 01:00", 2, "RANGE", exit_price, 0, balance, balance, -0.01)

# Bar 5: SELL (open short)
logger.log_action(5, "2024-01-01 01:15", 2, "RANGE", prices[5], -1, balance, balance, 0.0)
logger.open_trade(5, "2024-01-01 01:15", "short", prices[5], 0.01, "RANGE")

# Bar 6: track MFE
logger.update_open_trade(prices[6])
logger.log_action(6, "2024-01-01 01:30", 0, "RANGE", prices[6], -1, balance, balance + 3.0, 0.003)

# Bar 7: BUY (close short, profit)
gross = (1998.0 - prices[7]) * 0.01 * 100
logger.close_trade(7, "2024-01-01 01:45", prices[7], gross, 0.07, 0.04, "VOLATILE", "signal")
balance += gross - 0.07 - 0.04
logger.log_action(7, "2024-01-01 01:45", 1, "VOLATILE", prices[7], 0, balance, balance, 0.0)

logger.close_run(
    final_balance=balance,
    total_return=(balance - 10000.0) / 10000.0 * 100,
    sharpe=0.0,
    max_drawdown=0.0,
    total_trades=2,
    data_start="2024-01-01 00:00",
    data_end="2024-01-01 01:45",
    n_bars=8,
)

# Verify
conn = sqlite3.connect(str(DB_PATH))
n_actions = conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
n_trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
n_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
trades = conn.execute("SELECT direction, entry_price, exit_price, net_pnl, mae, mfe, exit_reason FROM trades").fetchall()
actions = conn.execute("SELECT action_name, COUNT(*) FROM actions GROUP BY action_name").fetchall()
conn.close()

print(f"Runs in DB:    {n_runs}")
print(f"Actions in DB: {n_actions}")
print(f"Trades in DB:  {n_trades}")
print(f"\nAction distribution:")
for name, count in actions:
    print(f"  {name}: {count}")
print(f"\nTrade details:")
for t in trades:
    print(f"  {t[0]:5s} entry={t[1]} exit={t[2]} pnl={t[3]:.4f} MAE={t[4]:.2f} MFE={t[5]:.2f} reason={t[6]}")

assert n_runs == 1, "Run summary not written"
assert n_actions == 8, f"Expected 8 actions, got {n_actions}"
assert n_trades == 2, f"Expected 2 trades, got {n_trades}"
print("\nALL ASSERTIONS PASSED")