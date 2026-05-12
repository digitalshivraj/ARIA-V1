"""
Aurum Neural Edge — Feature Engine

Pure feature calculations replicated from core/ANE_V18_Pro.py.
All functions take a pandas DataFrame of M1 OHLC bars (with optional volume)
and return computed features. No MT5 dependencies, no I/O, fully testable.

Used by:
- Backtester (tests/backtest_engine.py) for historical replay
- Live bot (core/ANE_V18_Pro.py) eventually, after Phase 2 verification

Reference: Every function below traces to a specific line in ANE_V18_Pro.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


# ============================================================
# Core feature extraction
# Replicates _extract_features() in ANE_V18_Pro.py line 208
# ============================================================
def extract_core_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the 4 core features the autoencoder and HMM expect.

    Input: DataFrame with columns: time, open, high, low, close
    Output: DataFrame with ret, vol, hl_spread, sma_dist (NaN rows dropped)
    """
    out = df.copy()
    out["ret"] = np.log(out["close"] / out["close"].shift(1))
    out["vol"] = out["ret"].rolling(60).std()
    out["hl_spread"] = out["high"] - out["low"]

    sma_mean = out["close"].rolling(60).mean()
    sma_std = out["close"].rolling(60).std() + 1e-8
    out["sma_dist"] = (out["close"] - sma_mean) / sma_std

    return out.dropna().reset_index(drop=True)


# ============================================================
# ATR — Average True Range
# Replicates _calculate_live_atr() in ANE_V18_Pro.py line 223
# ============================================================
def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Compute rolling ATR on M1 bars.

    Input: DataFrame with high, low, close (close used for prev close)
    Output: Series of ATR values aligned to input index
    """
    h_l = df["high"] - df["low"]
    h_pc = (df["high"] - df["close"].shift(1)).abs()
    l_pc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ============================================================
# H1 trend direction
# Replicates _get_h1_trend_direction in V19 design / line 158-166
# ============================================================
def h1_trend_direction(h1_df: pd.DataFrame, ema_period: int = 20) -> Optional[str]:
    """
    Macro trend lock from H1 data.

    Input: DataFrame of H1 bars with close column (>= ema_period+5 bars)
    Output: "BUY" / "SELL" / None
    """
    if h1_df is None or len(h1_df) < ema_period + 2:
        return None
    ema20 = h1_df["close"].ewm(span=ema_period, adjust=False).mean().iloc[-1]
    close = h1_df["close"].iloc[-1]
    if close > ema20:
        return "BUY"
    if close < ema20:
        return "SELL"
    return None


# ============================================================
# ADX — momentum filter on M5
# Wilder's ADX, replicates the V19 _get_adx implementation
# ============================================================
def calculate_adx(m5_df: pd.DataFrame, period: int = 14) -> float:
    """
    Compute Wilder's ADX on M5 bars.

    Input: DataFrame of M5 bars with high, low, close (>= period*2 bars)
    Output: Final ADX value as float (0 if insufficient data)
    """
    if m5_df is None or len(m5_df) < period * 2:
        return 0.0
    df = m5_df.copy()
    df["h_l"] = df["high"] - df["low"]
    df["h_pc"] = (df["high"] - df["close"].shift(1)).abs()
    df["l_pc"] = (df["low"] - df["close"].shift(1)).abs()
    df["tr"] = df[["h_l", "h_pc", "l_pc"]].max(axis=1)
    df["dm_plus"] = np.where(
        (df["high"] - df["high"].shift(1)) > (df["low"].shift(1) - df["low"]),
        np.maximum(df["high"] - df["high"].shift(1), 0),
        0,
    )
    df["dm_minus"] = np.where(
        (df["low"].shift(1) - df["low"]) > (df["high"] - df["high"].shift(1)),
        np.maximum(df["low"].shift(1) - df["low"], 0),
        0,
    )
    atr = df["tr"].ewm(alpha=1 / period, adjust=False).mean()
    di_plus = 100 * df["dm_plus"].ewm(alpha=1 / period, adjust=False).mean() / (atr + 1e-8)
    di_minus = 100 * df["dm_minus"].ewm(alpha=1 / period, adjust=False).mean() / (atr + 1e-8)
    dx = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus + 1e-8)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return float(adx.iloc[-1])


# ============================================================
# M1 EMA pair (5, 20) + slope
# Replicates lines 802-805 in ANE_V18_Pro.py
# ============================================================
def calculate_m1_emas(m1_df: pd.DataFrame, fast: int = 5, slow: int = 20) -> dict:
    """
    Compute EMA5, EMA20, and normalized slope from M1 close prices.

    Input: DataFrame of M1 bars with close column (>= 30 bars)
    Output: dict with ema5, ema20, slope (slope = (ema5 - ema20) / ema20)
    """
    if m1_df is None or len(m1_df) < slow + 5:
        return {"ema5": None, "ema20": None, "slope": None}
    ema_fast = m1_df["close"].ewm(span=fast, adjust=False).mean().iloc[-1]
    ema_slow = m1_df["close"].ewm(span=slow, adjust=False).mean().iloc[-1]
    slope = (ema_fast - ema_slow) / ema_slow if ema_slow != 0 else 0.0
    return {
        "ema5": float(ema_fast),
        "ema20": float(ema_slow),
        "slope": float(slope),
    }


# ============================================================
# M5 pullback detection
# Replicates V19 _get_m5_pullback_entry logic
# ============================================================
def m5_pullback_signal(
    m5_df: pd.DataFrame,
    h1_direction: Optional[str],
    current_price: float,
    band: float = 1.50,
    ema_period: int = 20,
) -> Optional[str]:
    """
    Detect pullback to M5 EMA20 in trend direction.

    Returns "BUY" / "SELL" / None
    """
    if h1_direction is None or m5_df is None or len(m5_df) < ema_period + 5:
        return None
    m5_ema = m5_df["close"].ewm(span=ema_period, adjust=False).mean().iloc[-1]
    if h1_direction == "BUY":
        near_ema = current_price <= m5_ema + band
        resuming = current_price > m5_ema
        if near_ema and resuming:
            return "BUY"
    elif h1_direction == "SELL":
        near_ema = current_price >= m5_ema - band
        resuming = current_price < m5_ema
        if near_ema and resuming:
            return "SELL"
    return None


# ============================================================
# VPOC — Volume Point of Control (M1 OHLC approximation)
# Live bot uses raw ticks; backtester approximates from M1 bars
# Replicates the time-decay weighting from line 656-668
# ============================================================
def calculate_vpoc_from_bars(
    m1_df: pd.DataFrame,
    lookback_minutes: int = 120,
    half_life_seconds: float = 7200.0,
    recent_boost_seconds: float = 3600.0,
    recent_boost_factor: float = 3.0,
    bin_size: float = 0.5,
) -> Optional[float]:
    """
    Approximate VPOC from M1 bars when ticks are unavailable.

    Each bar contributes to its midpoint price level, weighted by:
    - Exponential decay: exp(-ln(2)/half_life * age_seconds)
    - Recent boost: 3x weight if age < 1 hour

    Returns the price level (rounded to bin_size) with max weight.
    """
    if m1_df is None or len(m1_df) < 5:
        return None
    df = m1_df.tail(lookback_minutes).copy()
    if len(df) < 5:
        return None

    if "time" in df.columns:
        latest_time = df["time"].iloc[-1]
        if hasattr(latest_time, "timestamp"):
            latest_ts = latest_time.timestamp()
            df["age"] = df["time"].apply(lambda t: latest_ts - t.timestamp())
        else:
            latest_ts = float(latest_time)
            df["age"] = latest_ts - df["time"].astype(float)
    else:
        df["age"] = (len(df) - 1 - np.arange(len(df))) * 60.0

    decay_rate = np.log(2) / half_life_seconds
    weight = np.exp(-decay_rate * df["age"])
    weight = np.where(df["age"] < recent_boost_seconds, weight * recent_boost_factor, weight)

    midpoint = (df["high"] + df["low"]) / 2.0
    df["lvl"] = (midpoint / bin_size).round() * bin_size
    df["weight"] = weight

    grouped = df.groupby("lvl")["weight"].sum()
    if grouped.empty:
        return None
    return float(grouped.idxmax())


# ============================================================
# Composite snapshot — what the bot needs at decision time
# ============================================================
def compute_decision_snapshot(
    m1_df: pd.DataFrame,
    m5_df: pd.DataFrame,
    h1_df: pd.DataFrame,
) -> dict:
    """
    Single call that returns everything needed to make a trade decision.

    Returns dict with: core features (last row), atr, h1_direction,
    adx, ema_data, vpoc, current_price.
    """
    snap = {
        "current_price": float(m1_df["close"].iloc[-1]) if len(m1_df) > 0 else None,
        "atr": float(calculate_atr(m1_df, period=14).iloc[-1])
        if len(m1_df) >= 15 else None,
        "h1_direction": h1_trend_direction(h1_df, ema_period=20),
        "adx": calculate_adx(m5_df, period=14),
        "emas": calculate_m1_emas(m1_df, fast=5, slow=20),
        "vpoc": calculate_vpoc_from_bars(m1_df),
    }

    core = extract_core_features(m1_df)
    if len(core) > 0:
        last = core.iloc[-1]
        snap["features"] = {
            "ret": float(last["ret"]),
            "vol": float(last["vol"]),
            "hl_spread": float(last["hl_spread"]),
            "sma_dist": float(last["sma_dist"]),
        }
    else:
        snap["features"] = None

    return snap
