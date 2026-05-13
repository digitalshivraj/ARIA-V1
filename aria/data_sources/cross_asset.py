"""
ARIA V1 - Cross-Asset Feature Module

Pulls daily DXY and US10Y from yfinance, computes momentum features,
and provides a join function that forward-fills onto any H1 index.

Per ARIA_PHILOSOPHY.md Principle 5 (Realistic Simulation):
  - We use the PREVIOUS day's close. No look-ahead.
  - Cross-asset data is timestamped at end-of-day UTC. An H1 bar at
    2024-01-05 09:00 UTC will see the close of 2024-01-04, not 2024-01-05.
  - If yfinance has gaps (holidays), we forward-fill from the last known
    value. This is realistic - a trader on a market holiday uses the
    last available print.

Per Principle 2 (Reproducibility):
  - We cache pulled data to a local Parquet file so re-runs are
    deterministic and offline-capable.
"""
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


CACHE_DIR = Path(r"C:\Aurum_Neural_Edge\data") / "cross_asset_cache"


def _pull_yfinance(ticker: str, start: str = "2003-01-01",
                   end: Optional[str] = None) -> pd.DataFrame:
    """Pull daily OHLC from yfinance. Cached to disk."""
    import yfinance as yf

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{ticker.replace('^','').replace('-','_')}.csv"

    if cache_file.exists():
        print(f"  Cache hit: {cache_file.name}")
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
    else:
        print(f"  Downloading {ticker} from yfinance...")
        df = yf.download(ticker, start=start, end=end,
                         auto_adjust=False, progress=False)
        if df.empty:
            raise RuntimeError(f"yfinance returned no data for {ticker}")
        # Handle yfinance MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Close"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        df.to_csv(cache_file)
        print(f"  Saved cache: {cache_file.name}  ({len(df):,} rows)")

    return df


def _compute_features(df_daily: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Daily close + 1d/5d/20d rate of change."""
    f = pd.DataFrame(index=df_daily.index)
    f[f"{prefix}_close"] = df_daily["Close"]
    f[f"{prefix}_roc_1d"] = df_daily["Close"].pct_change(1)
    f[f"{prefix}_roc_5d"] = df_daily["Close"].pct_change(5)
    f[f"{prefix}_roc_20d"] = df_daily["Close"].pct_change(20)
    return f


def load_cross_asset_features(start: str = "2003-01-01",
                              end: Optional[str] = None) -> pd.DataFrame:
    """
    Returns a daily-indexed DataFrame with DXY + US10Y momentum features.

    Columns:
      dxy_close, dxy_roc_1d, dxy_roc_5d, dxy_roc_20d,
      us10y_close, us10y_roc_1d, us10y_roc_5d, us10y_roc_20d
    """
    print("Loading DXY (US Dollar Index)...")
    dxy = _pull_yfinance("DX-Y.NYB", start=start, end=end)
    dxy_f = _compute_features(dxy, "dxy")

    print("Loading US10Y (10-Year Treasury Yield)...")
    us10y = _pull_yfinance("^TNX", start=start, end=end)
    us10y_f = _compute_features(us10y, "us10y")

    print("Aligning DXY and US10Y on daily index...")
    merged = dxy_f.join(us10y_f, how="outer").sort_index()
    merged = merged.ffill()  # forward-fill across holidays/missing days
    merged = merged.dropna()  # drop initial NaN-window
    print(f"Cross-asset daily matrix: {len(merged):,} rows x {len(merged.columns)} columns")
    return merged


def join_cross_asset_to_h1(h1_features: pd.DataFrame,
                           cross_asset_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Forward-fill daily cross-asset values onto an H1 index.
    Uses PREVIOUS day's close to avoid look-ahead.
    """
    if not isinstance(h1_features.index, pd.DatetimeIndex):
        raise ValueError("h1_features must have a DatetimeIndex")
    if not isinstance(cross_asset_daily.index, pd.DatetimeIndex):
        raise ValueError("cross_asset_daily must have a DatetimeIndex")

    # Shift daily data by one day so an H1 bar on day D sees day D-1's close
    shifted = cross_asset_daily.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)

    # Floor each H1 timestamp to midnight to look up the daily value,
    # then forward-fill within the day
    merged = pd.merge_asof(
        h1_features.sort_index(),
        shifted.sort_index(),
        left_index=True, right_index=True,
        direction="backward",
    )
    return merged


if __name__ == "__main__":
    # Smoke test: pull data, show head/tail
    df = load_cross_asset_features(start="2003-01-01")
    print("\nHead:")
    print(df.head(3))
    print("\nTail:")
    print(df.tail(3))
    print(f"\nNaN count: {df.isnull().sum().sum()}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Total rows: {len(df):,}")