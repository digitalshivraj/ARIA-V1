"""
ARIA V1 - Multi-Timeframe Feature Engine
Computes technical features on M15, H1, D1 and merges into one row per M15 bar.
"""

import pandas as pd
import numpy as np
from aria.data_pipeline import load_m1_data, resample_ohlcv

def compute_atr(df, period=14):
    """Average True Range."""
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def compute_adx(df, period=14):
    """Average Directional Index (simplified)."""
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0)
    minus_dm = np.where((down > up) & (down > 0), down, 0)
    atr = compute_atr(df, period)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], 0)
    return dx.rolling(period).mean()

def compute_features_m15(df):
    """Features computed on M15 bars."""
    f = pd.DataFrame(index=df.index)
    f["m15_return"] = df["Close"].pct_change()
    f["m15_volatility"] = f["m15_return"].rolling(20).std()
    f["m15_atr"] = compute_atr(df, 14)
    f["m15_adx"] = compute_adx(df, 14)
    f["m15_ema20"] = df["Close"].ewm(span=20).mean()
    f["m15_ema50"] = df["Close"].ewm(span=50).mean()
    f["m15_ema_cross"] = f["m15_ema20"] - f["m15_ema50"]
    f["m15_rsi"] = compute_rsi(df["Close"], 14)
    f["m15_close"] = df["Close"]
    f["m15_volume"] = df["Volume"]
    f["m15_vol_ma"] = df["Volume"].rolling(20).mean()
    f["m15_vol_ratio"] = f["m15_volume"] / f["m15_vol_ma"]
    return f

def compute_rsi(series, period=14):
    """Relative Strength Index."""
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_features_h1(df):
    """Features computed on H1 bars — trend context."""
    f = pd.DataFrame(index=df.index)
    f["h1_trend"] = np.where(
        df["Close"] > df["Close"].ewm(span=20).mean(), 1, -1
    )
    f["h1_atr"] = compute_atr(df, 14)
    f["h1_return"] = df["Close"].pct_change()
    f["h1_ema20"] = df["Close"].ewm(span=20).mean()
    f["h1_adx"] = compute_adx(df, 14)
    return f

def compute_features_d1(df):
    """Features computed on D1 bars — macro context."""
    f = pd.DataFrame(index=df.index)
    f["d1_trend"] = np.where(
        df["Close"] > df["Close"].ewm(span=20).mean(), 1, -1
    )
    f["d1_return"] = df["Close"].pct_change()
    f["d1_atr"] = compute_atr(df, 14)
    return f

def build_feature_matrix(df_m15, df_h1, df_d1):
    """Merge all timeframe features into M15 index."""
    print("Computing M15 features...")
    feat_m15 = compute_features_m15(df_m15)

    print("Computing H1 features...")
    feat_h1 = compute_features_h1(df_h1)

    print("Computing D1 features...")
    feat_d1 = compute_features_d1(df_d1)

    print("Merging timeframes...")
    merged = feat_m15.copy()
    merged = pd.merge_asof(
        merged.sort_index(), feat_h1.sort_index(),
        left_index=True, right_index=True, direction="backward"
    )
    merged = pd.merge_asof(
        merged.sort_index(), feat_d1.sort_index(),
        left_index=True, right_index=True, direction="backward"
    )

    merged = merged.dropna()
    print(f"Feature matrix: {len(merged):,} rows x {len(merged.columns)} columns")
    return merged

if __name__ == "__main__":
    df_m1 = load_m1_data()
    df_m15 = resample_ohlcv(df_m1, "15min")
    df_h1 = resample_ohlcv(df_m1, "1h")
    df_d1 = resample_ohlcv(df_m1, "1D")

    features = build_feature_matrix(df_m15, df_h1, df_d1)
    print("\nFeature columns:")
    for col in features.columns:
        print(f"  {col}")
    print(f"\nDate range: {features.index[0]} to {features.index[-1]}")
    print(f"NaN check: {features.isnull().sum().sum()} nulls")