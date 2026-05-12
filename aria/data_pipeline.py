"""
ARIA V1 - Data Pipeline
Loads M1 data, resamples to M15/H1/D1, validates output.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
DATA_DIR = PROJECT_ROOT / "data"
RAW_FILE = DATA_DIR / "5may2003_10may2026XAUUSD-M1.csv"

def load_m1_data():
    """Load and parse raw M1 CSV."""
    print("Loading M1 data...")
    df = pd.read_csv(RAW_FILE)
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    df = df.set_index("Datetime")
    df = df.drop(columns=["Date", "Time"])
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    print(f"M1 loaded: {len(df):,} bars | {df.index[0]} to {df.index[-1]}")
    return df

def resample_ohlcv(df, timeframe):
    """Resample M1 dataframe to target timeframe."""
    ohlc = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }
    resampled = df.resample(timeframe).agg(ohlc).dropna()
    return resampled

def build_all_timeframes(df_m1):
    """Build M15, H1, D1 from M1."""
    print("Resampling to M15...")
    df_m15 = resample_ohlcv(df_m1, "15min")
    print(f"M15: {len(df_m15):,} bars")

    print("Resampling to H1...")
    df_h1 = resample_ohlcv(df_m1, "1h")
    print(f"H1:  {len(df_h1):,} bars")

    print("Resampling to D1...")
    df_d1 = resample_ohlcv(df_m1, "1D")
    print(f"D1:  {len(df_d1):,} bars")

    return df_m15, df_h1, df_d1

def validate_data(df, name):
    """Basic data quality checks."""
    issues = []
    nulls = df.isnull().sum().sum()
    if nulls > 0:
        issues.append(f"NULL values: {nulls}")
    neg_prices = (df[["Open","High","Low","Close"]] <= 0).sum().sum()
    if neg_prices > 0:
        issues.append(f"Non-positive prices: {neg_prices}")
    hl_violations = (df["High"] < df["Low"]).sum()
    if hl_violations > 0:
        issues.append(f"High < Low violations: {hl_violations}")
    if issues:
        print(f"[{name}] ISSUES: {issues}")
    else:
        print(f"[{name}] Validation PASSED ✓")

if __name__ == "__main__":
    df_m1 = load_m1_data()
    validate_data(df_m1, "M1")
    df_m15, df_h1, df_d1 = build_all_timeframes(df_m1)
    validate_data(df_m15, "M15")
    validate_data(df_h1, "H1")
    validate_data(df_d1, "D1")
    print("\nData pipeline complete.")