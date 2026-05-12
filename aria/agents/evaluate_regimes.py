"""
ARIA V1 - Per-Regime Agent Evaluation
Tests each regime agent on its matching regime in 2023-2024 test data.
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

def evaluate_agent(model, features, labels):
    env = ARIATradingEnv(features, labels)
    obs, _ = env.reset()
    done = False
    balances = [INITIAL_BALANCE]

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        balances.append(info["equity"])

    balances = np.array(balances)
    returns = np.diff(balances) / balances[:-1]
    final_balance = balances[-1]
    total_return = (final_balance - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    max_dd = ((balances - np.maximum.accumulate(balances)) / np.maximum.accumulate(balances)).min() * 100
    sharpe = (np.mean(returns) / (np.std(returns) + 1e-8)) * np.sqrt(252 * 24 * 4)

    return {
        "final_balance": final_balance,
        "total_return": total_return,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "trades": info["trade_count"],
        "bars": len(features)
    }

if __name__ == "__main__":
    print("Loading data...")
    df_m1 = load_m1_data()
    df_m15 = resample_ohlcv(df_m1, "15min")
    df_h1  = resample_ohlcv(df_m1, "1h")
    df_d1  = resample_ohlcv(df_m1, "1D")
    features = build_feature_matrix(df_m15, df_h1, df_d1)

    print("Loading regime labels for 2023-2024...")
    hmm_model, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
    test_features = features[(features.index.year >= 2023) & (features.index.year <= 2024)]
    X = test_features[REGIME_FEATURES].values
    hidden_states = hmm_model.predict(X)
    labels = pd.Series(hidden_states, index=test_features.index).map(label_map)

    print(f"Test bars: {len(test_features):,}")
    print(f"Regime distribution: {labels.value_counts().to_dict()}")

    print("\n=== Per-Regime Agent Evaluation (2023-2024) ===")
    results = {}
    for regime in ["TREND", "RANGE", "VOLATILE"]:
        mask = labels == regime
        regime_feat = test_features.loc[mask].copy()
        regime_labels = labels.loc[mask].copy()

        if len(regime_feat) < 100:
            print(f"\n[{regime}] Not enough test bars")
            continue

        model_path = MODELS_DIR / f"aria_ppo_{regime.lower()}.zip"
        model = PPO.load(model_path)
        r = evaluate_agent(model, regime_feat, regime_labels)
        results[regime] = r

        print(f"\n[{regime}] ({r['bars']:,} bars)")
        print(f"  Final Balance : ${r['final_balance']:,.2f}")
        print(f"  Total Return  : {r['total_return']:.2f}%")
        print(f"  Max Drawdown  : {r['max_drawdown']:.2f}%")
        print(f"  Sharpe Ratio  : {r['sharpe']:.3f}")
        print(f"  Total Trades  : {r['trades']}")

    print("\n=== Summary ===")
    for regime, r in results.items():
        status = "PASS" if r["total_return"] > 0 else "FAIL"
        print(f"  {regime:10s}: {r['total_return']:+.2f}% | Sharpe: {r['sharpe']:.3f} | [{status}]")
