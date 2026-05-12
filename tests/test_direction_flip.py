"""
Quick experimental backtest with FLIPPED direction logic in KILL_ZONE mode.
Does NOT modify ml/v18_logic.py — uses a custom evaluate_entry override.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from feature_engine import calculate_vpoc_from_bars
from v18_logic import (
    HMM_MIN_CONFIDENCE, MAX_SESSION_LOSS, MAX_SPREAD_ALLOWED,
    POST_TRADE_COOLDOWN, SHALLOW_MAGNET, TREND_OVERRIDE,
    MAX_OPEN_POSITIONS, EntryDecision,
    compute_trade_levels, StealthState, update_stealth, CircuitBreakerState,
    is_rollover_dead_zone, session_loss_breached,
)
from market_sim import (
    load_xauusd_csv, derive_bid_ask, apply_slippage,
    init_trade_ledger, write_trade, clear_trade_ledger,
    OpenPosition, CompletedTrade, update_excursions, compute_pnl,
    DEFAULT_SPREAD_POINTS,
)

NY = ZoneInfo("America/New_York")
HMM_TRAIN_INTERVAL = 1000
HMM_LOOKBACK = 1000
FEATURE_LOOKBACK = 65


def evaluate_entry_flipped(
    *, now_ny, session_pnl, cb_state, current_ts, last_trade_ts,
    spread, open_positions, regime, hmm_confidence, ofi_clear,
    h1_direction, ema5, ema20, current_price, vpoc,
):
    """Same as evaluate_entry but KILL_ZONE direction is flipped (momentum, not mean rev)."""
    if session_loss_breached(session_pnl):
        return EntryDecision(False, reason="session_loss")
    if cb_state.is_paused(current_ts):
        return EntryDecision(False, reason="cb_paused")
    if is_rollover_dead_zone(now_ny):
        return EntryDecision(False, reason="dead_zone")
    elapsed = current_ts - last_trade_ts
    if elapsed < POST_TRADE_COOLDOWN:
        return EntryDecision(False, reason="cooldown")
    if spread > MAX_SPREAD_ALLOWED:
        return EntryDecision(False, reason="spread")
    if open_positions >= MAX_OPEN_POSITIONS:
        return EntryDecision(False, reason="cap")
    regime_hot = False
    if hmm_confidence >= HMM_MIN_CONFIDENCE:
        if regime == "KILL_ZONE" or (TREND_OVERRIDE and regime == "TREND"):
            regime_hot = True
    if not regime_hot:
        return EntryDecision(False, reason=f"cold_{regime}")
    if not ofi_clear:
        return EntryDecision(False, reason="ofi")
    if ema5 is None or ema20 is None:
        return EntryDecision(False, reason="no_emas")

    direction = None
    if regime == "TREND":
        if h1_direction == "BUY" and ema5 > ema20:
            direction = "BUY"
        elif h1_direction == "SELL" and ema5 < ema20:
            direction = "SELL"
    elif regime == "KILL_ZONE":
        if vpoc is None:
            return EntryDecision(False, reason="no_vpoc")
        dist = abs(current_price - vpoc)
        if dist >= SHALLOW_MAGNET:
            return EntryDecision(False, reason="vpoc_far")
        # *** FLIPPED LOGIC: momentum continuation instead of mean reversion ***
        if current_price > vpoc and ema5 > ema20:
            direction = "BUY"
        elif current_price < vpoc and ema5 < ema20:
            direction = "SELL"

    if direction is None:
        return EntryDecision(False, reason="no_dir")
    return EntryDecision(True, direction=direction, reason="passed")


class RollingHMM:
    def __init__(self):
        self.model = None
        self.sorted_idx = None
        self.last_train_bar = -HMM_TRAIN_INTERVAL

    def maybe_retrain(self, bar_idx, features_df):
        if bar_idx - self.last_train_bar < HMM_TRAIN_INTERVAL:
            return
        if len(features_df) < HMM_LOOKBACK:
            return
        train = features_df.tail(HMM_LOOKBACK)[["ret", "vol", "hl_spread", "sma_dist"]].values
        try:
            m = GaussianHMM(n_components=3, covariance_type="full", n_iter=50, random_state=42)
            m.fit(train)
            states = m.predict(train)
            vol_means = [train[:, 1][states == i].mean() if (states == i).any() else 0.0 for i in range(3)]
            self.sorted_idx = np.argsort(vol_means)
            self.model = m
            self.last_train_bar = bar_idx
        except Exception:
            pass

    def classify(self, latest):
        if self.model is None or self.sorted_idx is None:
            return "VOID", 0.0
        try:
            probs = self.model.predict_proba(latest.reshape(1, -1))[0]
            confidence = float(probs.max())
            state = int(probs.argmax())
            if confidence < HMM_MIN_CONFIDENCE:
                return "VOID", confidence
            if state == self.sorted_idx[1]:
                return "VOID", confidence
            if state == self.sorted_idx[0]:
                return "TREND", confidence
            if state == self.sorted_idx[2]:
                return "KILL_ZONE", confidence
            return "VOID", confidence
        except Exception:
            return "VOID", 0.0


def precompute_features(df):
    out = df.copy()
    out["ret"] = np.log(out["close"] / out["close"].shift(1))
    out["vol"] = out["ret"].rolling(60).std()
    out["hl_spread"] = out["high"] - out["low"]
    out["sma_dist"] = ((out["close"] - out["close"].rolling(60).mean()) / (out["close"].rolling(60).std() + 1e-8))
    h_l = out["high"] - out["low"]
    h_pc = (out["high"] - out["close"].shift(1)).abs()
    l_pc = (out["low"] - out["close"].shift(1)).abs()
    tr = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
    out["atr"] = tr.rolling(14).mean()
    out["ema5"] = out["close"].ewm(span=5, adjust=False).mean()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    return out


def resample_h1(df):
    indexed = df.set_index("time")
    h1 = pd.DataFrame({
        "close": indexed["close"].resample("1h").last(),
    }).dropna()
    h1["ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    return h1


def run():
    csv_path = PROJECT_ROOT / "data" / "XAUUSD_2018_2026_M1.csv"
    db_path = PROJECT_ROOT / "live" / "backtest_flipped.db"

    print("=" * 60)
    print("FLIPPED DIRECTION EXPERIMENT")
    print("KILL_ZONE: BUY above VPOC + bull EMAs (momentum)")
    print("           SELL below VPOC + bear EMAs (momentum)")
    print("=" * 60)

    print("\nLoading Jan 2026...")
    raw = load_xauusd_csv(csv_path, start_date="2026-01-01", end_date="2026-01-31")
    feat = precompute_features(raw)
    h1 = resample_h1(raw)
    print(f"  {len(feat):,} bars, {len(h1):,} H1 bars")

    conn = init_trade_ledger(db_path)
    clear_trade_ledger(conn)

    hmm = RollingHMM()
    cb = CircuitBreakerState()
    open_pos = None
    stealth = None
    last_trade_ts = 0.0
    session_pnl = 0.0
    current_session_date = None
    trades = 0
    t0 = time.time()

    for i in range(FEATURE_LOOKBACK, len(feat)):
        bar = feat.iloc[i]
        bar_time = bar["time"]
        bar_ts = bar_time.timestamp()
        ny_time = bar_time.tz_localize("UTC").astimezone(NY) if bar_time.tz is None else bar_time.astimezone(NY)
        ny_date = ny_time.date()
        if ny_date != current_session_date:
            current_session_date = ny_date
            session_pnl = 0.0

        if pd.isna(bar["vol"]) or pd.isna(bar["atr"]) or pd.isna(bar["ema20"]):
            continue

        feat_window = feat.iloc[max(0, i - HMM_LOOKBACK):i + 1].dropna(
            subset=["ret", "vol", "hl_spread", "sma_dist"]
        )
        hmm.maybe_retrain(i, feat_window)
        latest = np.array([bar["ret"], bar["vol"], bar["hl_spread"], bar["sma_dist"]])
        regime, hmm_conf = hmm.classify(latest)

        bid, ask = derive_bid_ask(bar["close"])

        if open_pos is not None and stealth is not None:
            update_excursions(open_pos, bar["high"], bar["low"])
            bar_h, bar_l = float(bar["high"]), float(bar["low"])
            from v18_logic import StealthOutcome, COMMISSION_OFFSET

            hit_tp = hit_sl = False
            if open_pos.direction == "BUY":
                if stealth.levels.hard_tp != 0.0 and bar_h >= stealth.levels.hard_tp:
                    hit_tp = True
                if bar_l <= stealth.stealth_sl:
                    hit_sl = True
            else:
                if stealth.levels.hard_tp != 0.0 and bar_l <= stealth.levels.hard_tp:
                    hit_tp = True
                if bar_h >= stealth.stealth_sl:
                    hit_sl = True

            if hit_tp:
                outcome = StealthOutcome(state=stealth, closed=True, exit_reason="tp_hit",
                                          exit_price=stealth.levels.hard_tp, is_win=True)
            elif hit_sl:
                entry = stealth.levels.entry_price
                offset = entry + COMMISSION_OFFSET if open_pos.direction == "BUY" else entry - COMMISSION_OFFSET
                is_win = stealth.stealth_sl >= offset if open_pos.direction == "BUY" else stealth.stealth_sl <= offset
                outcome = StealthOutcome(state=stealth, closed=True,
                                          exit_reason="sl_hit_with_profit" if is_win else "sl_hit_loss",
                                          exit_price=stealth.stealth_sl, is_win=is_win)
            else:
                outcome = update_stealth(stealth, bid=bid, ask=ask)

            stealth = outcome.state
            if outcome.closed:
                exit_price = apply_slippage(outcome.exit_price, "SELL" if open_pos.direction == "BUY" else "BUY")
                pnl_pts, pnl_usd = compute_pnl(open_pos, exit_price)
                if open_pos.direction == "BUY":
                    mfe_pts = open_pos.mfe_price - open_pos.entry_price
                    mae_pts = open_pos.entry_price - open_pos.mae_price
                else:
                    mfe_pts = open_pos.entry_price - open_pos.mfe_price
                    mae_pts = open_pos.mae_price - open_pos.entry_price
                trade = CompletedTrade(
                    entry_time=open_pos.entry_time, entry_price=open_pos.entry_price,
                    direction=open_pos.direction, regime=open_pos.regime,
                    exit_time=str(bar_time), exit_price=exit_price,
                    exit_reason=outcome.exit_reason, bars_held=i - open_pos.entry_bar_idx,
                    pnl_points=round(pnl_pts, 5), pnl_dollars=round(pnl_usd, 4),
                    mfe_points=round(mfe_pts, 5), mae_points=round(mae_pts, 5),
                    atr_at_entry=open_pos.atr_at_entry,
                    h1_dir_at_entry=open_pos.h1_dir_at_entry,
                    hmm_confidence=open_pos.hmm_confidence,
                )
                write_trade(conn, trade)
                trades += 1
                cb.record_outcome(outcome.is_win, bar_ts)
                session_pnl += pnl_usd
                last_trade_ts = bar_ts
                open_pos = None
                stealth = None
                continue

        if open_pos is not None:
            continue

        recent_h1 = h1[h1.index <= bar_time]
        if len(recent_h1) < 22:
            continue
        last_h1 = recent_h1.iloc[-1]
        h1_dir = "BUY" if last_h1["close"] > last_h1["ema20"] else ("SELL" if last_h1["close"] < last_h1["ema20"] else None)

        vpoc = calculate_vpoc_from_bars(feat.iloc[max(0, i - 120):i + 1])

        decision = evaluate_entry_flipped(
            now_ny=ny_time, session_pnl=session_pnl, cb_state=cb,
            current_ts=bar_ts, last_trade_ts=last_trade_ts,
            spread=DEFAULT_SPREAD_POINTS, open_positions=0, regime=regime,
            hmm_confidence=hmm_conf, ofi_clear=True, h1_direction=h1_dir,
            ema5=float(bar["ema5"]), ema20=float(bar["ema20"]),
            current_price=float(bar["close"]), vpoc=vpoc,
        )
        if not decision.can_trade:
            continue

        entry_side = decision.direction
        entry_raw = ask if entry_side == "BUY" else bid
        entry_price = apply_slippage(entry_raw, entry_side)
        levels = compute_trade_levels(entry_price=entry_price, direction=entry_side,
                                       atr=float(bar["atr"]), regime=regime)
        stealth = StealthState.initial(levels)
        open_pos = OpenPosition(
            entry_time=str(bar_time), entry_price=entry_price, entry_bar_idx=i,
            direction=entry_side, regime=regime, atr_at_entry=float(bar["atr"]),
            h1_dir_at_entry=h1_dir or "NONE", hmm_confidence=hmm_conf,
            mfe_price=entry_price, mae_price=entry_price,
        )

    elapsed = time.time() - t0
    df = pd.read_sql_query("SELECT * FROM trades", conn)
    conn.close()

    print(f"\nElapsed: {elapsed:.1f}s, trades: {len(df)}")
    if len(df) == 0:
        print("No trades. Check logic.")
        return
    wins = (df["pnl_dollars"] > 0).sum()
    losses = (df["pnl_dollars"] <= 0).sum()
    net = df["pnl_dollars"].sum()
    gw = df.loc[df["pnl_dollars"] > 0, "pnl_dollars"].sum()
    gl = abs(df.loc[df["pnl_dollars"] <= 0, "pnl_dollars"].sum())
    pf = gw / gl if gl > 0 else float("inf")
    print(f"\nNet PnL:      ${net:+,.2f}")
    print(f"Win rate:     {wins/(wins+losses)*100:.1f}%  ({wins}W / {losses}L)")
    print(f"Profit factor: {pf:.2f}")
    print(f"\nBy regime:")
    for r in df["regime"].unique():
        sub = df[df["regime"] == r]
        wr = (sub["pnl_dollars"] > 0).sum() / len(sub) * 100
        print(f"  {r:10s}  trades={len(sub):4d}  pnl=${sub['pnl_dollars'].sum():+8.2f}  WR={wr:.1f}%")


if __name__ == "__main__":
    run()