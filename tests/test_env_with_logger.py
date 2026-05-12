"""
Integration test: ARIATradingEnv + TradeLogger on real ARIA data.
Runs the existing trend agent on a 2000-bar slice of 2024 data
with full logging enabled. Verifies database contents.
"""
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
import pandas as pd
import joblib
from stable_baselines3 import PPO

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.gym.trading_env import ARIATradingEnv, INITIAL_BALANCE
from aria.regime.hmm_classifier import REGIME_FEATURES
from aria.diagnostics.trade_logger import TradeLogger

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "tests" / "_test_env_logger.db"

if DB_PATH.exists():
    DB_PATH.unlink()

print("Loading data...")
df_m1 = load_m1_data()
df_m15 = resample_ohlcv(df_m1, "15min")
df_h1  = resample_ohlcv(df_m1, "1h")
df_d1  = resample_ohlcv(df_m1, "1D")
features = build_feature_matrix(df_m15, df_h1, df_d1)

print("Loading HMM and labelling 2024 slice...")
hmm_model, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
slice_features = features[features.index.year == 2024].iloc[:2000].copy()
X = slice_features[REGIME_FEATURES].values
hidden_states = hmm_model.predict(X)
labels = pd.Series(hidden_states, index=slice_features.index).map(label_map)
print(f"Test slice: {len(slice_features):,} bars from {slice_features.index[0]} to {slice_features.index[-1]}")
print(f"Regime mix: {labels.value_counts().to_dict()}")

print("Loading trend agent...")
model = PPO.load(MODELS_DIR / "aria_ppo_trend.zip")

print("Running env with logger...")
logger = TradeLogger(
    DB_PATH,
    agent_name="aria_ppo_trend",
    notes="integration test - 2000 bars of 2024 with full logging"
)
env = ARIATradingEnv(slice_features, labels, logger=logger)
obs, _ = env.reset()
done = False
final_info = None

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, info = env.step(action)
    final_info = info

logger.close_run(
    final_balance=final_info["balance"],
    total_return=(final_info["balance"] - INITIAL_BALANCE) / INITIAL_BALANCE * 100,
    sharpe=0.0,
    max_drawdown=0.0,
    total_trades=final_info["trade_count"],
    data_start=str(slice_features.index[0]),
    data_end=str(slice_features.index[-1]),
    n_bars=len(slice_features),
)

# Verify the database
print("\nVerifying database...")
conn = sqlite3.connect(str(DB_PATH))
n_actions = conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
n_trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
n_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]

action_dist = conn.execute(
    "SELECT action_name, COUNT(*) FROM actions GROUP BY action_name"
).fetchall()

regime_action_dist = conn.execute("""
    SELECT regime, action_name, COUNT(*)
    FROM actions
    GROUP BY regime, action_name
    ORDER BY regime, action_name
""").fetchall()

trade_summary = conn.execute("""
    SELECT
        COUNT(*) as n,
        SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) as wins,
        SUM(CASE WHEN net_pnl < 0 THEN 1 ELSE 0 END) as losses,
        ROUND(AVG(net_pnl), 4) as avg_pnl,
        ROUND(AVG(holding_bars), 1) as avg_hold,
        ROUND(MIN(net_pnl), 4) as worst,
        ROUND(MAX(net_pnl), 4) as best
    FROM trades
""").fetchone()

conn.close()

print(f"\nRuns:    {n_runs}")
print(f"Actions: {n_actions:,}")
print(f"Trades:  {n_trades:,}")

print(f"\nOverall action distribution:")
for name, cnt in action_dist:
    pct = cnt / n_actions * 100
    print(f"  {name:5s}: {cnt:6,} ({pct:5.1f}%)")

print(f"\nAction by regime:")
for regime, action_name, cnt in regime_action_dist:
    print(f"  {regime:10s} {action_name:5s}: {cnt:,}")

print(f"\nTrade summary:")
n, wins, losses, avg_pnl, avg_hold, worst, best = trade_summary
if n and n > 0:
    win_rate = wins / n * 100
    print(f"  Trades:     {n}")
    print(f"  Wins:       {wins} ({win_rate:.1f}%)")
    print(f"  Losses:     {losses}")
    print(f"  Avg PnL:    {avg_pnl}")
    print(f"  Best/Worst: {best} / {worst}")
    print(f"  Avg hold:   {avg_hold} bars")
else:
    print("  No trades recorded")

print(f"\nFinal balance: ${final_info['balance']:.2f}")
print(f"DB path: {DB_PATH}")
print("INTEGRATION TEST PASSED" if n_actions > 0 else "FAILED - no actions logged")