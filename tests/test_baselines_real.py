"""
Real-data baseline test.
Runs all 4 baselines on the same 2000-bar 2024 slice we used for the
trend agent, with full TradeLogger logging. Reports apples-to-apples
comparison numbers.
"""
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
import pandas as pd
import joblib

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.gym.trading_env import ARIATradingEnv, INITIAL_BALANCE
from aria.regime.hmm_classifier import REGIME_FEATURES
from aria.diagnostics.trade_logger import TradeLogger
from aria.agents.baselines import get_all_baselines

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "tests" / "_test_baselines_real.db"

if DB_PATH.exists():
    DB_PATH.unlink()

print("Loading data...")
df_m1 = load_m1_data()
df_m15 = resample_ohlcv(df_m1, "15min")
df_h1  = resample_ohlcv(df_m1, "1h")
df_d1  = resample_ohlcv(df_m1, "1D")
features = build_feature_matrix(df_m15, df_h1, df_d1)

print("Labelling 2024 slice...")
hmm_model, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
slice_features = features[features.index.year == 2024].iloc[:2000].copy()
X = slice_features[REGIME_FEATURES].values
hidden_states = hmm_model.predict(X)
labels = pd.Series(hidden_states, index=slice_features.index).map(label_map)
print(f"Slice: {len(slice_features):,} bars from {slice_features.index[0]} to {slice_features.index[-1]}")

# Run every baseline through the same env, same data, with logging
results = []
for name, agent in get_all_baselines().items():
    print(f"\nRunning baseline: {name}")
    agent.reset()
    logger = TradeLogger(
        DB_PATH,
        run_id=f"baseline_{name}",
        agent_name=f"baseline_{name}",
        notes=f"phase 5.5 baseline comparison - {name}"
    )
    env = ARIATradingEnv(slice_features, labels, logger=logger)
    obs, _ = env.reset()
    done = False
    info = None
    actions = []
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        actions.append(int(action))
        obs, reward, done, _, info = env.step(action)

    logger.close_run(
        final_balance=info["balance"],
        total_return=(info["balance"] - INITIAL_BALANCE) / INITIAL_BALANCE * 100,
        sharpe=0.0,
        max_drawdown=0.0,
        total_trades=info["trade_count"],
        data_start=str(slice_features.index[0]),
        data_end=str(slice_features.index[-1]),
        n_bars=len(slice_features),
    )

    a = np.array(actions)
    results.append({
        "name": name,
        "final_balance": info["balance"],
        "return_pct": (info["balance"] - INITIAL_BALANCE) / INITIAL_BALANCE * 100,
        "trades": info["trade_count"],
        "hold": int((a == 0).sum()),
        "buy":  int((a == 1).sum()),
        "sell": int((a == 2).sum()),
    })

# ----------------------------------------------------------------------
# Pull per-run trade stats from the DB for a richer comparison
# ----------------------------------------------------------------------
conn = sqlite3.connect(str(DB_PATH))

print("\n" + "=" * 80)
print(f"BASELINE COMPARISON - 2000 bars of 2024 (Jan 1 to Jan 31)")
print("=" * 80)
print(f"\n{'Agent':<14} {'Return %':>10} {'Trades':>7} {'WinRate %':>10} {'AvgPnL $':>10}")
print("-" * 60)

for r in results:
    run_id = f"baseline_{r['name']}"
    stats = conn.execute("""
        SELECT
            COUNT(*) AS n,
            SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) AS wins,
            AVG(net_pnl) AS avg_pnl
        FROM trades WHERE run_id = ?
    """, (run_id,)).fetchone()
    n_t, wins, avg_pnl = stats
    if n_t and n_t > 0:
        win_rate = wins / n_t * 100
        print(f"{r['name']:<14} {r['return_pct']:>9.2f}% {r['trades']:>7} "
              f"{win_rate:>9.1f}% {avg_pnl:>10.4f}")
    else:
        print(f"{r['name']:<14} {r['return_pct']:>9.2f}% {r['trades']:>7} "
              f"{'-':>10} {'-':>10}")

print("\nAction distribution by baseline:")
print(f"{'Agent':<14} {'HOLD':>6} {'BUY':>6} {'SELL':>6}")
print("-" * 35)
for r in results:
    print(f"{r['name']:<14} {r['hold']:>6} {r['buy']:>6} {r['sell']:>6}")

conn.close()

print(f"\nDB path: {DB_PATH}")
print("\nThese numbers are your honest comparison floor.")
print("Any future trained agent must beat ALL of these to claim an edge.")