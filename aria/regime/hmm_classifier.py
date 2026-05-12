"""
ARIA V1 - HMM Regime Classifier
Trains a 3-state HMM on M15 features to detect TREND / RANGE / VOLATILE regimes.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from hmmlearn.hmm import GaussianHMM
from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix

# --- Paths ---
PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"

# Features used for regime detection
REGIME_FEATURES = [
    "m15_return",
    "m15_volatility",
    "m15_atr",
    "m15_adx",
    "m15_ema_cross",
    "h1_trend",
    "h1_adx"
]

REGIME_NAMES = {0: "RANGE", 1: "TREND", 2: "VOLATILE"}

def train_hmm(features, n_states=3, n_iter=100):
    """Train Gaussian HMM on regime features."""
    X = features[REGIME_FEATURES].values
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        random_state=42,
        verbose=False
    )
    model.fit(X)
    print(f"HMM trained | Converged: {model.monitor_.converged}")
    return model

def assign_regime_labels(model, features):
    """Predict regime for each bar and assign human-readable labels."""
    X = features[REGIME_FEATURES].values
    hidden_states = model.predict(X)

    # Auto-label regimes by volatility level
    state_vol = {}
    for state in range(model.n_components):
        mask = hidden_states == state
        state_vol[state] = features.loc[mask, "m15_volatility"].mean()

    sorted_states = sorted(state_vol, key=state_vol.get)
    label_map = {
        sorted_states[0]: "RANGE",
        sorted_states[1]: "TREND",
        sorted_states[2]: "VOLATILE"
    }

    labels = pd.Series(hidden_states, index=features.index).map(label_map)
    return labels, label_map

def print_regime_stats(labels, features):
    """Print distribution and stats per regime."""
    print("\n--- Regime Distribution ---")
    counts = labels.value_counts()
    total = len(labels)
    for regime, count in counts.items():
        pct = count / total * 100
        print(f"  {regime:10s}: {count:,} bars ({pct:.1f}%)")

    print("\n--- Volatility per Regime ---")
    for regime in ["TREND", "RANGE", "VOLATILE"]:
        mask = labels == regime
        vol = features.loc[mask, "m15_volatility"].mean()
        adx = features.loc[mask, "m15_adx"].mean()
        print(f"  {regime:10s}: vol={vol:.6f} | adx={adx:.2f}")

if __name__ == "__main__":
    print("Loading data...")
    df_m1 = load_m1_data()
    df_m15 = resample_ohlcv(df_m1, "15min")
    df_h1  = resample_ohlcv(df_m1, "1h")
    df_d1  = resample_ohlcv(df_m1, "1D")

    print("Building features...")
    features = build_feature_matrix(df_m15, df_h1, df_d1)

    # Train on 2003-2022 only (keep 2023-2026 for testing)
    train_features = features[features.index.year <= 2022]
    print(f"Training on {len(train_features):,} bars (2003-2022)")

    print("Training HMM...")
    model = train_hmm(train_features)

    print("Assigning regime labels...")
    labels, label_map = assign_regime_labels(model, train_features)
    print(f"Label map: {label_map}")

    print_regime_stats(labels, train_features)

    # Save model
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump((model, label_map), MODELS_DIR / "aria_hmm.pkl")
    print(f"\nHMM saved to models/aria_hmm.pkl")