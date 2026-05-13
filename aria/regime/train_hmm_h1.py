"""
ARIA V1 - Train HMM regime classifier on H1 data.

Phase 5.7.1: We are pivoting from M15 to H1 as the primary trading
timeframe. This script trains a new HMM on H1 feature data and saves
it as models/aria_hmm_h1.pkl, leaving the original M15 HMM intact.

Per ARIA_PHILOSOPHY.md Principle 2 (Reproducibility): same regime
labelling philosophy (3 states, auto-labeled by volatility), just on
the timeframe we now believe is correct for gold.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import (
    compute_atr, compute_adx, compute_rsi
)

MODELS_DIR = PROJECT_ROOT / "models"

# Same features the M15 HMM used, but computed on H1 bars
REGIME_FEATURES_H1 = [
    "h1_return",
    "h1_volatility",
    "h1_atr",
    "h1_adx",
    "h1_ema_cross",
    "d1_trend",
    "d1_adx",
]


def build_h1_features(df_h1, df_d1):
    """Compute H1-level regime features + D1 context."""
    print("Computing H1 features...")
    f = pd.DataFrame(index=df_h1.index)
    f["h1_return"] = df_h1["Close"].pct_change()
    f["h1_volatility"] = f["h1_return"].rolling(20).std()
    f["h1_atr"] = compute_atr(df_h1, 14)
    f["h1_adx"] = compute_adx(df_h1, 14)
    f["h1_ema20"] = df_h1["Close"].ewm(span=20).mean()
    f["h1_ema50"] = df_h1["Close"].ewm(span=50).mean()
    f["h1_ema_cross"] = f["h1_ema20"] - f["h1_ema50"]
    f["h1_close"] = df_h1["Close"]

    print("Computing D1 context features...")
    fd = pd.DataFrame(index=df_d1.index)
    fd["d1_close"] = df_d1["Close"]
    fd["d1_ema20"] = df_d1["Close"].ewm(span=20).mean()
    fd["d1_trend"] = np.where(df_d1["Close"] > fd["d1_ema20"], 1, -1)
    fd["d1_adx"] = compute_adx(df_d1, 14)
    fd["d1_atr"] = compute_atr(df_d1, 14)

    print("Merging H1 + D1...")
    merged = pd.merge_asof(
        f.sort_index(), fd.sort_index(),
        left_index=True, right_index=True, direction="backward"
    )
    merged = merged.dropna()
    print(f"H1 feature matrix: {len(merged):,} rows x {len(merged.columns)} columns")
    return merged


def train_hmm(features, n_states=3, n_iter=100):
    X = features[REGIME_FEATURES_H1].values
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        random_state=42,
        verbose=False,
    )
    model.fit(X)
    print(f"HMM trained | Converged: {model.monitor_.converged}")
    return model


def assign_labels(model, features):
    X = features[REGIME_FEATURES_H1].values
    hidden_states = model.predict(X)

    state_vol = {}
    for s in range(model.n_components):
        mask = hidden_states == s
        state_vol[s] = float(features.loc[mask, "h1_volatility"].mean())
    sorted_states = sorted(state_vol, key=state_vol.get)
    label_map = {
        sorted_states[0]: "RANGE",
        sorted_states[1]: "TREND",
        sorted_states[2]: "VOLATILE",
    }
    labels = pd.Series(hidden_states, index=features.index).map(label_map)
    return labels, label_map


def main():
    print("Loading M1 data...")
    df_m1 = load_m1_data()
    df_h1 = resample_ohlcv(df_m1, "1h")
    df_d1 = resample_ohlcv(df_m1, "1D")
    print(f"H1 bars: {len(df_h1):,}  |  D1 bars: {len(df_d1):,}")

    features = build_h1_features(df_h1, df_d1)

    # Train on 2003-2022, hold out 2023+ entirely
    train = features[features.index.year <= 2022]
    print(f"Training on {len(train):,} bars (2003 to 2022)")

    model = train_hmm(train)
    labels, label_map = assign_labels(model, train)
    print(f"Label map: {label_map}")

    print("\n--- Regime distribution on training set ---")
    counts = labels.value_counts()
    total = len(labels)
    for regime, n in counts.items():
        print(f"  {regime:10s}: {n:,} bars ({n/total*100:.1f}%)")

    print("\n--- Volatility per regime ---")
    # Align labels with training-window features explicitly
    feat_aligned = features.loc[labels.index]
    for regime in ["TREND", "RANGE", "VOLATILE"]:
        mask = (labels == regime).values
        vol = float(feat_aligned["h1_volatility"].values[mask].mean())
        adx = float(feat_aligned["h1_adx"].values[mask].mean())
        print(f"  {regime:10s}: vol={vol:.6f} | adx={adx:.2f}")

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / "aria_hmm_h1.pkl"
    joblib.dump((model, label_map), out)
    print(f"\nHMM saved to {out}")


if __name__ == "__main__":
    main()