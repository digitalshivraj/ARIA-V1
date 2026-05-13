"""
ARIA V1 - H1 Feature Engine (Phase 5.7.2 + 5.7.3)

Builds the master feature matrix for the H1 pivot. Combines:
  1. H1 technical features (price-derived, same family as M15 engine)
  2. D1 context features (macro trend regime)
  3. Cross-asset features (DXY + US10Y, forward-filled from daily)
  4. Sine/cosine hour-of-day encoding (biological clock)
  5. Session indicator features (Asian/London/NY/overlap)

Per ARIA_PHILOSOPHY.md Principle 5 (Realistic Simulation): no look-ahead.
Cross-asset uses previous day's close. Session features use bar-time only.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import compute_atr, compute_adx, compute_rsi
from aria.data_sources.cross_asset import (
    load_cross_asset_features, join_cross_asset_to_h1
)


# ----------------------------------------------------------------------
# 1. H1 technical features
# ----------------------------------------------------------------------
def compute_h1_technicals(df_h1):
    f = pd.DataFrame(index=df_h1.index)
    f["h1_return"] = df_h1["Close"].pct_change()
    f["h1_volatility"] = f["h1_return"].rolling(20).std()
    f["h1_atr"] = compute_atr(df_h1, 14)
    f["h1_adx"] = compute_adx(df_h1, 14)
    f["h1_ema20"] = df_h1["Close"].ewm(span=20).mean()
    f["h1_ema50"] = df_h1["Close"].ewm(span=50).mean()
    f["h1_ema_cross"] = f["h1_ema20"] - f["h1_ema50"]
    f["h1_rsi"] = compute_rsi(df_h1["Close"], 14)
    f["h1_close"] = df_h1["Close"]
    f["h1_volume"] = df_h1["Volume"]
    f["h1_vol_ma"] = df_h1["Volume"].rolling(20).mean()
    f["h1_vol_ratio"] = f["h1_volume"] / f["h1_vol_ma"]
    return f


# ----------------------------------------------------------------------
# 2. D1 context features
# ----------------------------------------------------------------------
def compute_d1_context(df_d1):
    f = pd.DataFrame(index=df_d1.index)
    f["d1_close"] = df_d1["Close"]
    f["d1_ema20"] = df_d1["Close"].ewm(span=20).mean()
    f["d1_trend"] = np.where(df_d1["Close"] > f["d1_ema20"], 1, -1)
    f["d1_adx"] = compute_adx(df_d1, 14)
    f["d1_atr"] = compute_atr(df_d1, 14)
    f["d1_return"] = df_d1["Close"].pct_change()
    return f


# ----------------------------------------------------------------------
# 3. Sine/cosine hour-of-day encoding
# ----------------------------------------------------------------------
def add_time_encoding(features):
    """
    Continuous hour-of-day representation. Captures liquidity rhythm
    without ordinal artefacts (hour 23 is close to hour 0).
    """
    hours = features.index.hour + features.index.minute / 60.0
    features["time_sin"] = np.sin(2 * np.pi * hours / 24.0)
    features["time_cos"] = np.cos(2 * np.pi * hours / 24.0)
    return features


# ----------------------------------------------------------------------
# 4. Session indicator features (UTC times)
# ----------------------------------------------------------------------
def add_session_indicators(features):
    """
    Trading sessions in UTC (approx, ignoring DST nuance):
      Asian:    23:00 - 08:00
      London:   07:00 - 16:00
      NY:       12:00 - 21:00
      Overlap:  12:00 - 16:00  (London + NY, highest liquidity)
    """
    hour = features.index.hour
    features["sess_asian"]   = ((hour >= 23) | (hour < 8)).astype(int)
    features["sess_london"]  = ((hour >= 7) & (hour < 16)).astype(int)
    features["sess_ny"]      = ((hour >= 12) & (hour < 21)).astype(int)
    features["sess_overlap"] = ((hour >= 12) & (hour < 16)).astype(int)
    return features


# ----------------------------------------------------------------------
# 5. Master assembly
# ----------------------------------------------------------------------
def build_h1_feature_matrix():
    print("=" * 70)
    print("  H1 Feature Engine - Phase 5.7.2 + 5.7.3")
    print("=" * 70)

    print("\n[1/5] Loading M1 -> H1 + D1 ...")
    df_m1 = load_m1_data()
    df_h1 = resample_ohlcv(df_m1, "1h")
    df_d1 = resample_ohlcv(df_m1, "1D")
    print(f"      H1 bars: {len(df_h1):,}  D1 bars: {len(df_d1):,}")

    print("\n[2/5] Computing H1 technicals ...")
    f_h1 = compute_h1_technicals(df_h1)
    print(f"      H1 features: {f_h1.shape[1]} columns")

    print("\n[3/5] Computing D1 context + merging ...")
    f_d1 = compute_d1_context(df_d1)
    merged = pd.merge_asof(
        f_h1.sort_index(), f_d1.sort_index(),
        left_index=True, right_index=True, direction="backward",
    )
    print(f"      After D1 merge: {merged.shape[1]} columns")

    print("\n[4/5] Loading + joining cross-asset (DXY, US10Y) ...")
    cross = load_cross_asset_features()
    merged = join_cross_asset_to_h1(merged, cross)
    print(f"      After cross-asset: {merged.shape[1]} columns")

    print("\n[5/5] Adding time encoding + session indicators ...")
    merged = add_time_encoding(merged)
    merged = add_session_indicators(merged)
    print(f"      Final feature matrix: {merged.shape[1]} columns")

    before = len(merged)
    merged = merged.dropna()
    print(f"\nDropped {before - len(merged):,} rows with NaN (warmup period).")
    print(f"Final usable bars: {len(merged):,}")
    print(f"Date range: {merged.index[0]} to {merged.index[-1]}")

    return merged


if __name__ == "__main__":
    features = build_h1_feature_matrix()
    print("\n--- Final feature column list ---")
    for i, col in enumerate(features.columns):
        print(f"  {i+1:2d}. {col}")
    print(f"\nNaN check: {features.isnull().sum().sum()} nulls")
    print(f"Memory: {features.memory_usage().sum() / 1024**2:.1f} MB")