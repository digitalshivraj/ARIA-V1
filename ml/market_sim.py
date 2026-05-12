"""
Aurum Neural Edge - Market Simulator

Loads historical M1 data and simulates the live trading environment:
- Bar-by-bar replay
- Bid/ask spread modeling
- Slippage on fills
- Position lifecycle (open, update, close)

Used by tests/backtest_engine.py to replay V18 logic on historical data.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Iterator
import numpy as np
import pandas as pd


# ============================================================
# Spread and slippage assumptions (XAUUSD demo-typical)
# ============================================================
DEFAULT_SPREAD_POINTS = 1.5   # average bid-ask spread in price units
DEFAULT_SLIPPAGE_POINTS = 0.5  # extra slip on entry/exit
COMMISSION_PER_LOT = 0.08      # 8 cents per micro-lot per side
LOT_SIZE = 0.01                # default micro-lot
CONTRACT_SIZE = 100.0          # XAUUSD contract size (oz per lot)


# ============================================================
# Data loader
# ============================================================
def load_xauusd_csv(
    csv_path: Path,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load M1 XAUUSD bars, parse timestamps, optionally filter by date range.

    Args:
        csv_path: path to data/XAUUSD_2018_2026_M1.csv
        start_date: ISO date 'YYYY-MM-DD' (inclusive)
        end_date:   ISO date 'YYYY-MM-DD' (inclusive)

    Returns DataFrame with columns: time (datetime), open, high, low, close, volume
    Indexed 0..N-1, sorted ascending by time.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.lower() for c in df.columns]

    # Combine Date (YYYYMMDD int) + Time (HH:MM:SS str) -> single datetime
    df["time"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="%Y%m%d %H:%M:%S",
        errors="coerce",
    )
    df = df.dropna(subset=["time"]).reset_index(drop=True)
    df = df[["time", "open", "high", "low", "close", "volume"]]

    if start_date:
        df = df[df["time"] >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df["time"] <= pd.Timestamp(end_date) + pd.Timedelta(days=1)]

    df = df.sort_values("time").reset_index(drop=True)
    return df


# ============================================================
# Synthetic bid/ask with spread
# ============================================================
def derive_bid_ask(close: float, spread_points: float = DEFAULT_SPREAD_POINTS) -> tuple[float, float]:
    """Spread sits symmetrically around the close price."""
    half = spread_points / 2.0
    bid = close - half
    ask = close + half
    return bid, ask


def apply_slippage(price: float, side: str, slip_points: float = DEFAULT_SLIPPAGE_POINTS) -> float:
    """
    Slippage on fills: BUY fills slightly higher, SELL fills slightly lower.

    side: "BUY" or "SELL" - the direction of the order being filled.
    """
    return price + slip_points if side == "BUY" else price - slip_points


# ============================================================
# Trade record
# ============================================================
@dataclass
class CompletedTrade:
    """Snapshot of one completed trade for the ledger."""
    entry_time: str
    entry_price: float
    direction: str                # "BUY" or "SELL"
    regime: str                   # KILL_ZONE, TREND, VOID
    exit_time: str
    exit_price: float
    exit_reason: str              # tp_hit, sl_hit_loss, sl_hit_with_profit
    bars_held: int
    pnl_points: float             # raw price difference (with sign for direction)
    pnl_dollars: float            # after commission
    mfe_points: float             # max favorable excursion
    mae_points: float             # max adverse excursion
    atr_at_entry: float
    h1_dir_at_entry: str
    hmm_confidence: float


# ============================================================
# Trade ledger (SQLite)
# ============================================================
def init_trade_ledger(db_path: Path) -> sqlite3.Connection:
    """Create or open the SQLite ledger for backtest results."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_time      TEXT,
            entry_price     REAL,
            direction       TEXT,
            regime          TEXT,
            exit_time       TEXT,
            exit_price      REAL,
            exit_reason     TEXT,
            bars_held       INTEGER,
            pnl_points      REAL,
            pnl_dollars     REAL,
            mfe_points      REAL,
            mae_points      REAL,
            atr_at_entry    REAL,
            h1_dir_at_entry TEXT,
            hmm_confidence  REAL
        )
    """)
    conn.commit()
    return conn


def write_trade(conn: sqlite3.Connection, trade: CompletedTrade) -> None:
    """Append one completed trade to the ledger."""
    d = asdict(trade)
    placeholders = ", ".join("?" for _ in d)
    columns = ", ".join(d.keys())
    conn.execute(
        f"INSERT INTO trades ({columns}) VALUES ({placeholders})",
        tuple(d.values()),
    )
    conn.commit()


def clear_trade_ledger(conn: sqlite3.Connection) -> None:
    """Wipe all trades. Useful for re-running a backtest from scratch."""
    conn.execute("DELETE FROM trades")
    conn.execute("DELETE FROM sqlite_sequence WHERE name='trades'")
    conn.commit()


# ============================================================
# Position tracker
# ============================================================
@dataclass
class OpenPosition:
    """Active position being tracked through the bar loop."""
    entry_time: str
    entry_price: float
    entry_bar_idx: int
    direction: str
    regime: str
    atr_at_entry: float
    h1_dir_at_entry: str
    hmm_confidence: float
    mfe_price: float       # best price seen so far
    mae_price: float       # worst price seen so far


def update_excursions(pos: OpenPosition, bar_high: float, bar_low: float) -> None:
    """Track MFE/MAE during position lifetime."""
    if pos.direction == "BUY":
        if bar_high > pos.mfe_price:
            pos.mfe_price = bar_high
        if bar_low < pos.mae_price:
            pos.mae_price = bar_low
    else:
        if bar_low < pos.mfe_price:
            pos.mfe_price = bar_low
        if bar_high > pos.mae_price:
            pos.mae_price = bar_high


def compute_pnl(
    pos: OpenPosition,
    exit_price: float,
    lot_size: float = LOT_SIZE,
    commission_per_lot: float = COMMISSION_PER_LOT,
) -> tuple[float, float]:
    """
    Compute PnL in points and dollars, including commission.
    Commission is round-trip (entry + exit).
    """
    if pos.direction == "BUY":
        pnl_points = exit_price - pos.entry_price
    else:
        pnl_points = pos.entry_price - exit_price

    gross_dollars = pnl_points * lot_size * CONTRACT_SIZE
    commission = commission_per_lot * 2  # round trip
    pnl_dollars = gross_dollars - commission
    return pnl_points, pnl_dollars