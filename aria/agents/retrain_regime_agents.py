"""
ARIA V1 - Retrain regime agents with fixed reward + 500K steps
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
    def __init__(self, regime, print_every=50000):
        super().__init__()
        self.regime = regime
        self.print_every = print_every

    def _on_step(self):
        if self.n_calls % self.print_every == 0:
            print(f"  [{self.regime}] Step {self.n_calls:,}")
        return True

def train_regime_agent(regime, features, labels):
    print(f"\nTraining [{regime}] agent...")
    mask = labels == regime
    regime_features = features.loc[mask].copy()
    regime_labels = labels.loc[mask].copy()
    print(f"  Bars: {len(regime_features):,}")

    env = ARIATradingEnv(regime_features, regime_labels)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        verbose=0
    )

    callback = TrainingCallback(regime, print_every=50000)
    model.learn(total_timesteps=500000, callback=callback)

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

    for regime in ["TREND", "RANGE", "VOLATILE"]:
        train_regime_agent(regime, train_features, labels)

    print("\nAll three agents retrained with 500K steps.")
