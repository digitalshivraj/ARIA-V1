"""
ARIA V1 - Baseline Agent Evaluation
Tests baseline PPO on 2023-2024 data (unseen during training).
"""
import sys
sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
import pandas as pd
from pathlib import Path
from stable_baselines3 import PPO
import joblib

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.gym.trading_env import ARIATradingEnv, INITIAL_BALANCE
from aria.regime.hmm_classifier import REGIME_FEATURES

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"

def evaluate_agent(model, env, features, labels):
    obs, _ = env.reset()
    done = False
    balances = [INITIAL_BALANCE]
    trades = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        balances.append(info["equity"])
        trades = info["trade_count"]

    balances = np.array(balances)
    returns = np.diff(balances) / balances[:-1]

    final_balance = balances[-1]
    total_return = (final_balance - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    max_dd = ((balances - np.maximum.accumulate(balances)) / np.maximum.accumulate(balances)).min() * 100
    sharpe = (np.mean(returns) / (np.std(returns) + 1e-8)) * np.sqrt(252 * 24 * 4)

    print(f"  Final Balance : ${final_balance:,.2f}")
    print(f"  Total Return  : {total_return:.2f}%")
    print(f"  Max Drawdown  : {max_dd:.2f}%")
    print(f"  Sharpe Ratio  : {sharpe:.3f}")
    print(f"  Total Trades  : {trades}")
    return total_return, sharpe, max_dd

if __name__ == "__main__":
    print("Loading data...")
    df_m1 = load_m1_data()
    df_m15 = resample_ohlcv(df_m1, "15min")
    df_h1  = resample_ohlcv(df_m1, "1h")
    df_d1  = resample_ohlcv(df_m1, "1D")
    features = build_feature_matrix(df_m15, df_h1, df_d1)

    print("Loading regime labels...")
    hmm_model, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
    test_features = features[(features.index.year >= 2023) & (features.index.year <= 2024)]
    X = test_features[REGIME_FEATURES].values
    hidden_states = hmm_model.predict(X)
    labels = pd.Series(hidden_states, index=test_features.index).map(label_map)

    print(f"Test data: {len(test_features):,} bars (2023-2024)")
    print(f"Regime distribution: {labels.value_counts().to_dict()}")

    print("Loading baseline PPO agent...")
    model = PPO.load(MODELS_DIR / "aria_ppo_baseline.zip")

    print("\nEvaluating on 2023-2024 test data...")
    env = ARIATradingEnv(test_features, labels)
    evaluate_agent(model, env, test_features, labels)
