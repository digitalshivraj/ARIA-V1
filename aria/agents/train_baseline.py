"""
ARIA V1 - PPO Agent Trainer
Trains first baseline PPO agent on full feature set.
"""
import sys
sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
import pandas as pd
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.gym.trading_env import ARIATradingEnv
import joblib

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"

class TrainingCallback(BaseCallback):
    def __init__(self, print_every=10000):
        super().__init__()
        self.print_every = print_every

    def _on_step(self):
        if self.n_calls % self.print_every == 0:
            print(f"  Step {self.n_calls:,} | Episodes: {self.model.num_timesteps:,}")
        return True

def load_training_data():
    print("Loading data...")
    df_m1 = load_m1_data()
    df_m15 = resample_ohlcv(df_m1, "15min")
    df_h1  = resample_ohlcv(df_m1, "1h")
    df_d1  = resample_ohlcv(df_m1, "1D")
    features = build_feature_matrix(df_m15, df_h1, df_d1)
    return features

def load_regime_labels(features):
    print("Loading regime labels...")
    model, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
    from aria.regime.hmm_classifier import REGIME_FEATURES
    train_features = features[features.index.year <= 2022]
    X = train_features[REGIME_FEATURES].values
    hidden_states = model.predict(X)
    labels = pd.Series(hidden_states, index=train_features.index).map(label_map)
    return labels

def train_baseline_agent(features, labels):
    print("Building environment...")
    train_feat = features[features.index.year <= 2022].copy()
    train_feat = train_feat.loc[labels.index]
    labels = labels.loc[train_feat.index]

    env = ARIATradingEnv(train_feat, labels)

    print("Checking environment...")
    check_env(env, warn=True)

    print("Training PPO agent...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=0,
        tensorboard_log=None
    )

    callback = TrainingCallback(print_every=10000)
    model.learn(total_timesteps=100000, callback=callback)

    save_path = MODELS_DIR / "aria_ppo_baseline.zip"
    model.save(save_path)
    print(f"Model saved to {save_path}")
    return model

if __name__ == "__main__":
    features = load_training_data()
    labels = load_regime_labels(features)
    print(f"Training data: {len(features[features.index.year <= 2022]):,} bars")
    print(f"Regime label sample: {labels.value_counts().to_dict()}")
    model = train_baseline_agent(features, labels)
    print("Phase 4 complete - baseline PPO agent trained.")
