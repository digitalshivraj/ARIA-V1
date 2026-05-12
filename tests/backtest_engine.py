"""
Aurum Neural Edge - Backtest Engine

Replays historical M1 bars through V18's decision logic.
Calls evaluate_entry() and update_stealth() exactly as the live bot does.
Writes every completed trade to live/backtest_trades.db for analysis.

Usage:
    python tests/backtest_engine.py --start 2026-01-01 --end 2026-01-31
    python tests/backtest_engine.py --start 2018-01-01 --end 2026-05-03
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

# Make ml/ importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from feature_engine import (
    extract_core_features, calculate_atr, calculate_adx,
    calculate_m1_emas, h1_trend_direction, calculate_vpoc_from_bars,
)
from v18_logic import (
    HMM_MIN_CONFIDENCE, evaluate_entry, compute_trade_levels,
    StealthState, update_stealth, CircuitBreakerState,
)
from market_sim import (
    load_xauusd_csv, derive_bid_ask, apply_slippage,
    init_trade_ledger, write_trade, clear_trade_ledger,
    OpenPosition, CompletedTrade, update_excursions, compute_pnl,
    DEFAULT_SPREAD_POINTS, DEFAULT_SLIPPAGE_POINTS,
)

NY = ZoneInfo("America/New_York")
HMM_TRAIN_INTERVAL = 1000  # retrain HMM every N bars (live bot does hourly)
HMM_LOOKBACK = 1000        # bars used for each HMM fit
FEATURE_LOOKBACK = 65      # bars needed for core features


# ============================================================
# HMM regime classifier
# ============================================================
class RollingHMM:
    """
    Wraps a GaussianHMM that retrains every N bars on a rolling window.
    Maps state index to regime label by sorting on volatility.
    """

    def __init__(self, n_components: int = 3):
        self.n_components = n_components
        self.model: GaussianHMM | None = None
        self.sorted_idx: np.ndarray | None = None
        self.last_train_bar: int = -HMM_TRAIN_INTERVAL

    def maybe_retrain(self, bar_idx: int, features_df: pd.DataFrame) -> None:
        if bar_idx - self.last_train_bar < HMM_TRAIN_INTERVAL:
            return
        if len(features_df) < HMM_LOOKBACK:
            return

        train = features_df.tail(HMM_LOOKBACK)[["ret", "vol", "hl_spread", "sma_dist"]].values
        try:
            model = GaussianHMM(n_components=self.n_components, covariance_type="full",
                                n_iter=50, random_state=42)
            model.fit(train)
            states = model.predict(train)
            vol_means = [train[:, 1][states == i].mean() if (states == i).any() else 0.0
                         for i in range(self.n_components)]
            self.sorted_idx = np.argsort(vol_means)  # low -> mid -> high vol
            self.model = model
            self.last_train_bar = bar_idx
        except Exception:
            pass

    def classify(self, latest_features: np.ndarray) -> tuple[str, float]:
        """Returns (regime_label, confidence) for one feature row."""
        if self.model is None or self.sorted_idx is None:
            return "VOID", 0.0
        try:
            probs = self.model.predict_proba(latest_features.reshape(1, -1))[0]
            confidence = float(probs.max())
            state = int(probs.argmax())

            if confidence < HMM_MIN_CONFIDENCE:
                return "VOID", confidence
            if state == self.sorted_idx[1]:   # mid vol = void
                return "VOID", confidence
            if state == self.sorted_idx[0]:   # low vol = trend
                return "TREND", confidence
            if state == self.sorted_idx[2]:   # high vol = kill zone
                return "KILL_ZONE", confidence
            return "VOID", confidence
        except Exception:
            return "VOID", 0.0


# ============================================================
# Feature precompute
# ============================================================
def precompute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all features once with vectorized pandas. Much faster than per-bar."""
    out = df.copy()
    out["ret"] = np.log(out["close"] / out["close"].shift(1))
    out["vol"] = out["ret"].rolling(60).std()
    out["hl_spread"] = out["high"] - out["low"]
    out["sma_dist"] = ((out["close"] - out["close"].rolling(60).mean())
                       / (out["close"].rolling(60).std() + 1e-8))

    # ATR
    h_l = out["high"] - out["low"]
    h_pc = (out["high"] - out["close"].shift(1)).abs()
    l_pc = (out["low"] - out["close"].shift(1)).abs()
    tr = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
    out["atr"] = tr.rolling(14).mean()

    # M1 EMAs
    out["ema5"] = out["close"].ewm(span=5, adjust=False).mean()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()

    return out


def resample_h1(df: pd.DataFrame) -> pd.DataFrame:
    """Build H1 bars from M1 for the H1 trend filter."""
    indexed = df.set_index("time")
    h1 = pd.DataFrame({
        "open":  indexed["open"].resample("1h").first(),
        "high":  indexed["high"].resample("1h").max(),
        "low":   indexed["low"].resample("1h").min(),
        "close": indexed["close"].resample("1h").last(),
    }).dropna()
    h1["ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    return h1


def resample_m5(df: pd.DataFrame) -> pd.DataFrame:
    """Build M5 bars for ADX calculation."""
    indexed = df.set_index("time")
    m5 = pd.DataFrame({
        "high":  indexed["high"].resample("5min").max(),
        "low":   indexed["low"].resample("5min").min(),
        "close": indexed["close"].resample("5min").last(),
    }).dropna()
    return m5


# ============================================================
# Main backtest loop
# ============================================================
def run_backtest(
    start_date: str,
    end_date: str,
    csv_path: Path,
    db_path: Path,
    progress_every: int = 50000,
) -> dict:
    """Walk through the bar series, simulating V18 trade decisions."""

    print(f"\nLoading data {start_date} -> {end_date}...")
    t0 = time.time()
    raw = load_xauusd_csv(csv_path, start_date=start_date, end_date=end_date)
    print(f"  loaded {len(raw):,} M1 bars in {time.time() - t0:.1f}s")

    print("Precomputing features (vectorized)...")
    t0 = time.time()
    feat = precompute_features(raw)
    h1 = resample_h1(raw)
    m5 = resample_m5(raw)
    print(f"  features computed in {time.time() - t0:.1f}s")

    # Initialize state
    print("Initializing trade ledger...")
    conn = init_trade_ledger(db_path)
    clear_trade_ledger(conn)

    hmm_engine = RollingHMM()
    cb_state = CircuitBreakerState()
    open_pos: OpenPosition | None = None
    stealth: StealthState | None = None
    last_trade_ts: float = 0.0
    session_pnl: float = 0.0
    current_session_date = None

    trades_count = 0
    skipped_no_features = 0

    # Pre-build a lookup from M1 time -> H1/M5 last bar index
    h1_times = h1.index
    m5_times = m5.index

    print("\nReplaying bars...")
    t_start = time.time()

    for i in range(FEATURE_LOOKBACK, len(feat)):
        bar = feat.iloc[i]
        bar_time: pd.Timestamp = bar["time"]
        bar_ts = bar_time.timestamp()

        # Reset session PnL at the start of each new NY day
        ny_time = bar_time.tz_localize("UTC").astimezone(NY) if bar_time.tz is None else bar_time.astimezone(NY)
        ny_date = ny_time.date()
        if ny_date != current_session_date:
            current_session_date = ny_date
            session_pnl = 0.0

        # Progress
        if i % progress_every == 0 and i > FEATURE_LOOKBACK:
            elapsed = time.time() - t_start
            rate = (i - FEATURE_LOOKBACK) / elapsed
            remaining = (len(feat) - i) / rate
            print(f"  bar {i:,}/{len(feat):,}  ({100*i/len(feat):.1f}%)  "
                  f"trades={trades_count}  rate={rate:.0f}/s  ETA={remaining/60:.1f}min")

        # Skip if features not ready
        if pd.isna(bar["vol"]) or pd.isna(bar["atr"]) or pd.isna(bar["ema20"]):
            skipped_no_features += 1
            continue

        # ============================================================
        # Update HMM regime classifier
        # ============================================================
        feat_window = feat.iloc[max(0, i - HMM_LOOKBACK):i + 1].dropna(
            subset=["ret", "vol", "hl_spread", "sma_dist"]
        )
        hmm_engine.maybe_retrain(i, feat_window)
        latest = np.array([bar["ret"], bar["vol"], bar["hl_spread"], bar["sma_dist"]])
        regime, hmm_confidence = hmm_engine.classify(latest)

        # ============================================================
        # If position open: update stealth manager
        # ============================================================
        bid, ask = derive_bid_ask(bar["close"])

        if open_pos is not None and stealth is not None:
            update_excursions(open_pos, bar["high"], bar["low"])

            bar_high = float(bar["high"])
            bar_low = float(bar["low"])
            hit_sl_intrabar = False
            hit_tp_intrabar = False

            if open_pos.direction == "BUY":
                if stealth.levels.hard_tp != 0.0 and bar_high >= stealth.levels.hard_tp:
                    hit_tp_intrabar = True
                if bar_low <= stealth.stealth_sl:
                    hit_sl_intrabar = True
            else:
                if stealth.levels.hard_tp != 0.0 and bar_low <= stealth.levels.hard_tp:
                    hit_tp_intrabar = True
                if bar_high >= stealth.stealth_sl:
                    hit_sl_intrabar = True

            if hit_tp_intrabar:
                from v18_logic import StealthOutcome
                outcome = StealthOutcome(
                    state=stealth, closed=True, exit_reason="tp_hit",
                    exit_price=stealth.levels.hard_tp, is_win=True,
                )
            elif hit_sl_intrabar:
                from v18_logic import StealthOutcome, COMMISSION_OFFSET
                entry = stealth.levels.entry_price
                offset = entry + COMMISSION_OFFSET if open_pos.direction == "BUY" else entry - COMMISSION_OFFSET
                if open_pos.direction == "BUY":
                    is_win = stealth.stealth_sl >= offset
                else:
                    is_win = stealth.stealth_sl <= offset
                outcome = StealthOutcome(
                    state=stealth, closed=True,
                    exit_reason="sl_hit_with_profit" if is_win else "sl_hit_loss",
                    exit_price=stealth.stealth_sl, is_win=is_win,
                )
            else:
                outcome = update_stealth(stealth, bid=bid, ask=ask)

            stealth = outcome.state

            if outcome.closed:
                exit_price = apply_slippage(
                    outcome.exit_price,
                    "SELL" if open_pos.direction == "BUY" else "BUY",
                )
                pnl_pts, pnl_usd = compute_pnl(open_pos, exit_price)
                bars_held = i - open_pos.entry_bar_idx

                if open_pos.direction == "BUY":
                    mfe_pts = open_pos.mfe_price - open_pos.entry_price
                    mae_pts = open_pos.entry_price - open_pos.mae_price
                else:
                    mfe_pts = open_pos.entry_price - open_pos.mfe_price
                    mae_pts = open_pos.mae_price - open_pos.entry_price

                trade = CompletedTrade(
                    entry_time=open_pos.entry_time,
                    entry_price=open_pos.entry_price,
                    direction=open_pos.direction,
                    regime=open_pos.regime,
                    exit_time=str(bar_time),
                    exit_price=exit_price,
                    exit_reason=outcome.exit_reason,
                    bars_held=bars_held,
                    pnl_points=round(pnl_pts, 5),
                    pnl_dollars=round(pnl_usd, 4),
                    mfe_points=round(mfe_pts, 5),
                    mae_points=round(mae_pts, 5),
                    atr_at_entry=open_pos.atr_at_entry,
                    h1_dir_at_entry=open_pos.h1_dir_at_entry,
                    hmm_confidence=open_pos.hmm_confidence,
                )
                write_trade(conn, trade)
                trades_count += 1

                # Update circuit breaker
                cb_state.record_outcome(outcome.is_win, bar_ts)

                # Update session PnL
                session_pnl += pnl_usd
                last_trade_ts = bar_ts

                open_pos = None
                stealth = None
                continue

        # ============================================================
        # Otherwise: try to enter new position
        # ============================================================
        if open_pos is not None:
            continue

        # Look up most recent H1 close vs EMA20
        recent_h1 = h1[h1.index <= bar_time]
        if len(recent_h1) < 22:
            continue
        last_h1 = recent_h1.iloc[-1]
        h1_dir = "BUY" if last_h1["close"] > last_h1["ema20"] else (
                  "SELL" if last_h1["close"] < last_h1["ema20"] else None)

        # VPOC approximation from M1 bars
        vpoc = calculate_vpoc_from_bars(feat.iloc[max(0, i - 120):i + 1])

        decision = evaluate_entry(
            now_ny=ny_time,
            session_pnl=session_pnl,
            cb_state=cb_state,
            current_ts=bar_ts,
            last_trade_ts=last_trade_ts,
            spread=DEFAULT_SPREAD_POINTS,
            open_positions=0,
            regime=regime,
            hmm_confidence=hmm_confidence,
            ofi_clear=True,           # we don't have L2 history; assume clear
            h1_direction=h1_dir,
            ema5=float(bar["ema5"]),
            ema20=float(bar["ema20"]),
            current_price=float(bar["close"]),
            vpoc=vpoc,
        )

        if not decision.can_trade:
            continue

        # ----- Open position -----
        entry_side = decision.direction
        entry_raw = ask if entry_side == "BUY" else bid
        entry_price = apply_slippage(entry_raw, entry_side)

        levels = compute_trade_levels(
            entry_price=entry_price,
            direction=entry_side,
            atr=float(bar["atr"]),
            regime=regime,
        )
        stealth = StealthState.initial(levels)

        open_pos = OpenPosition(
            entry_time=str(bar_time),
            entry_price=entry_price,
            entry_bar_idx=i,
            direction=entry_side,
            regime=regime,
            atr_at_entry=float(bar["atr"]),
            h1_dir_at_entry=h1_dir or "NONE",
            hmm_confidence=hmm_confidence,
            mfe_price=entry_price,
            mae_price=entry_price,
        )

    elapsed = time.time() - t_start
    print(f"\nReplay complete in {elapsed/60:.1f}min ({elapsed:.1f}s)")

    # Final stats
    df_trades = pd.read_sql_query("SELECT * FROM trades", conn)
    conn.close()

    return {
        "bars_processed": len(feat) - FEATURE_LOOKBACK,
        "skipped_no_features": skipped_no_features,
        "trades_total": len(df_trades),
        "elapsed_seconds": elapsed,
        "trades": df_trades,
    }


# ============================================================
# Entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="V18 Backtester")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end",   default="2026-01-31")
    args = parser.parse_args()

    csv_path = PROJECT_ROOT / "data" / "XAUUSD_2018_2026_M1.csv"
    db_path = PROJECT_ROOT / "live" / "backtest_trades.db"

    if not csv_path.exists():
        print(f"ERROR: CSV not found at {csv_path}")
        sys.exit(1)

    print("=" * 60)
    print("ANE V18 BACKTESTER")
    print("=" * 60)
    print(f"Range:    {args.start}  ->  {args.end}")
    print(f"CSV:      {csv_path}")
    print(f"Ledger:   {db_path}")

    result = run_backtest(args.start, args.end, csv_path, db_path)

    print("\n" + "=" * 60)
    print("BACKTEST SUMMARY")
    print("=" * 60)
    print(f"Bars processed:      {result['bars_processed']:,}")
    print(f"Skipped (no feats):  {result['skipped_no_features']:,}")
    print(f"Total trades:        {result['trades_total']:,}")
    print(f"Elapsed:             {result['elapsed_seconds']/60:.1f} minutes")

    if result["trades_total"] > 0:
        df = result["trades"]
        wins = (df["pnl_dollars"] > 0).sum()
        losses = (df["pnl_dollars"] <= 0).sum()
        net = df["pnl_dollars"].sum()
        avg_win = df.loc[df["pnl_dollars"] > 0, "pnl_dollars"].mean() if wins else 0
        avg_loss = df.loc[df["pnl_dollars"] <= 0, "pnl_dollars"].mean() if losses else 0
        gross_win = df.loc[df["pnl_dollars"] > 0, "pnl_dollars"].sum()
        gross_loss = abs(df.loc[df["pnl_dollars"] <= 0, "pnl_dollars"].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else float("inf")

        print(f"\nNet PnL:             ${net:,.2f}")
        print(f"Win rate:            {wins/(wins+losses)*100:.1f}%  ({wins}W / {losses}L)")
        print(f"Avg win:             ${avg_win:.2f}")
        print(f"Avg loss:            ${avg_loss:.2f}")
        print(f"Profit factor:       {pf:.2f}")

        print("\nBy regime:")
        for r in df["regime"].unique():
            sub = df[df["regime"] == r]
            print(f"  {r:10s}  trades={len(sub):4d}  pnl=${sub['pnl_dollars'].sum():+8.2f}  "
                  f"WR={(sub['pnl_dollars'] > 0).sum()/len(sub)*100:.1f}%")


if __name__ == "__main__":
    main()