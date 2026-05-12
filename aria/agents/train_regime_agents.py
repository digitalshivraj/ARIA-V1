"""
ARIA V1 - Per-Regime PPO Agent Trainer
Trains three separate PPO agents, one per regime: TREND / RANGE / VOLATILE
"""
import sys
sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
import pandas as pd
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import joblib

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.gym.trading_env import ARIATradingEnv
from aria.regime.hmm_classifier import REGIME_FEATURES

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"

class TrainingCallback(BaseCallback):
    def __init__(self, regime, print_every=10000):
        super().__init__()
        self.regime = regime
        self.print_every = print_every

    def _on_step(self):
        if self.n_calls % self.print_every == 0:
            print(f"  [{self.regime}] Step {self.n_calls:,}")
        return True

def train_regime_agent(regime, features, labels):
    print(f"\nTraining agent for regime: {regime}")
    mask = labels == regime
    regime_features = features.loc[mask].copy()
    regime_labels = labels.loc[mask].copy()
    print(f"  Bars in regime: {len(regime_features):,}")

    if len(regime_features) < 1000:
        print(f"  Skipping - not enough data")
        return None

    env = ARIATradingEnv(regime_features, regime_labels)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=0
    )

    callback = TrainingCallback(regime, print_every=10000)
    model.learn(total_timesteps=150000, callback=callback)

    save_path = MODELS_DIR / f"aria_ppo_{regime.lower()}.zip"
    model.save(save_path)
    print(f"  Saved: {save_path}")
    return model

if __name__ == "__main__":
    print("Loading data...")
    df_m1 = load_m1_data()
    df_m15 = resample_ohlcv(df_m1, "15min")
    df_h1  = resample_ohlcv(df_m1, "1h")
    df_d1  = resample_ohlcv(df_m1, "1D")
    features = build_feature_matrix(df_m15, df_h1, df_d1)

    print("Loading regime labels...")
    hmm_model, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
    train_features = features[features.index.year <= 2022]
    X = train_features[REGIME_FEATURES].values
    hidden_states = hmm_model.predict(X)
    labels = pd.Series(hidden_states, index=train_features.index).map(label_map)

    print(f"Training data: {len(train_features):,} bars")
    print(f"Regime distribution: {labels.value_counts().to_dict()}")

    for regime in ["TREND", "RANGE", "VOLATILE"]:
        train_regime_agent(regime, train_features, labels)

    print("\nAll three regime agents trained.")
    print("Models saved:")
    print("  models/aria_ppo_trend.zip")
    print("  models/aria_ppo_range.zip")
    print("  models/aria_ppo_volatile.zip")
