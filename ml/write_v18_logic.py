"""Helper that writes ml/v18_logic.py - the V18 decision logic module."""

V18_LOGIC = '''"""
Aurum Neural Edge - V18 Decision Logic

Pure decision functions extracted from core/ANE_V18_Pro.py.
Every function below traces to specific lines in the live bot.

These functions take feature snapshots as input and return decisions:
- Should we enter a trade? Which direction?
- What stop loss / take profit should we use?
- Has the trade hit its exit condition?
- Has the circuit breaker tripped?

Live bot does NOT yet import these (we extract first, refactor later).
Backtester imports these directly to replay V18 behavior on history.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Literal
from datetime import datetime, time as dt_time

# ============================================================
# Configuration constants (mirror core/ANE_V18_Pro.py lines 46-73)
# ============================================================
MAX_SESSION_LOSS = 90.00
TRAIL_ACTIVATION = 2.50
TIGHT_TRAIL_DIST = 0.50
POST_TRADE_COOLDOWN = 360
SHALLOW_MAGNET = 5.00
MAX_SPREAD_ALLOWED = 3.00
TREND_OVERRIDE = True
MAX_OPEN_POSITIONS = 1
HMM_MIN_CONFIDENCE = 0.60
COMMISSION_OFFSET = 0.25  # per-side commission in price units

# Circuit breaker
CIRCUIT_BREAKER_LOSSES = 3
CIRCUIT_BREAKER_PAUSE = 2700  # 45 minutes in seconds

# ATR multipliers for stops/targets
CATASTROPHE_ATR_MULT = 3.0  # hard SL
SOFT_TRAIL_ATR_MULT = 1.5   # trailing distance
KILLZONE_TP_ATR_MULT = 2.5  # take profit in KILL_ZONE
TREND_TP_ATR_MULT = 4.0     # take profit in TREND mode

Direction = Literal["BUY", "SELL"]
Regime = Literal["KILL_ZONE", "TREND", "VOID"]


# ============================================================
# Session and rollover gates
# Replicates is_rollover_dead_zone() line 421
# ============================================================
def is_rollover_dead_zone(now_ny: datetime) -> bool:
    """NY hours when liquidity is unsafe: 16:45-17:59 plus 19:00-20:59."""
    h = now_ny.hour
    if h in (19, 20):
        return True
    if h == 16 and now_ny.minute >= 45:
        return True
    if h == 17:
        return True
    return False


def session_loss_breached(session_pnl: float) -> bool:
    """True when daily loss cap is hit (line 411)."""
    return session_pnl <= -MAX_SESSION_LOSS


# ============================================================
# Circuit breaker state machine
# Replicates handle_trade_result() line 345
# ============================================================
@dataclass
class CircuitBreakerState:
    consecutive_losses: int = 0
    pause_until_ts: float = 0.0  # unix timestamp; 0 means not paused

    def record_outcome(self, win: bool, current_ts: float) -> bool:
        """
        Update state given a trade outcome.
        Returns True if circuit breaker just tripped.
        """
        if win:
            self.consecutive_losses = 0
            return False
        self.consecutive_losses += 1
        if self.consecutive_losses >= CIRCUIT_BREAKER_LOSSES:
            self.pause_until_ts = current_ts + CIRCUIT_BREAKER_PAUSE
            self.consecutive_losses = 0
            return True
        return False

    def is_paused(self, current_ts: float) -> bool:
        return current_ts < self.pause_until_ts


# ============================================================
# Entry gates
# Replicates the cascade in sniper_engine() lines 720-810
# ============================================================
@dataclass
class EntryDecision:
    """Outcome of running entry gates."""
    can_trade: bool
    direction: Optional[Direction] = None
    reason: str = ""
    cooldown_remaining_sec: float = 0.0


def evaluate_entry(
    *,
    now_ny: datetime,
    session_pnl: float,
    cb_state: CircuitBreakerState,
    current_ts: float,
    last_trade_ts: float,
    spread: float,
    open_positions: int,
    regime: Regime,
    hmm_confidence: float,    # 0.0 to 1.0
    ofi_clear: bool,
    h1_direction: Optional[Direction],
    ema5: Optional[float],
    ema20: Optional[float],
    current_price: float,
    vpoc: Optional[float],
) -> EntryDecision:
    """
    Returns EntryDecision telling the caller whether and how to enter a trade.
    Mirrors the gate cascade in V18 sniper_engine().
    """
    # Gate 1: session loss cap (line 411)
    if session_loss_breached(session_pnl):
        return EntryDecision(False, reason="session_loss_breached")

    # Gate 2: circuit breaker
    if cb_state.is_paused(current_ts):
        remaining = cb_state.pause_until_ts - current_ts
        return EntryDecision(False, reason=f"circuit_breaker_{int(remaining)}s")

    # Gate 3: rollover dead zone
    if is_rollover_dead_zone(now_ny):
        return EntryDecision(False, reason="rollover_dead_zone")

    # Gate 4: cooldown after last trade
    elapsed = current_ts - last_trade_ts
    if elapsed < POST_TRADE_COOLDOWN:
        return EntryDecision(
            False,
            reason="post_trade_cooldown",
            cooldown_remaining_sec=POST_TRADE_COOLDOWN - elapsed,
        )

    # Gate 5: spread
    if spread > MAX_SPREAD_ALLOWED:
        return EntryDecision(False, reason="spread_too_wide")

    # Gate 6: position cap
    if open_positions >= MAX_OPEN_POSITIONS:
        return EntryDecision(False, reason="position_cap")

    # Gate 7: regime + confidence (lines 759-762)
    regime_hot = False
    if hmm_confidence >= HMM_MIN_CONFIDENCE:
        if regime == "KILL_ZONE" or (TREND_OVERRIDE and regime == "TREND"):
            regime_hot = True
    if not regime_hot:
        return EntryDecision(False, reason=f"regime_cold_{regime}")

    # Gate 8: OFI
    if not ofi_clear:
        return EntryDecision(False, reason="ofi_wall")

    # Gate 9: direction logic
    if ema5 is None or ema20 is None:
        return EntryDecision(False, reason="emas_unavailable")

    direction: Optional[Direction] = None
    if regime == "TREND":
        if h1_direction == "BUY" and ema5 > ema20:
            direction = "BUY"
        elif h1_direction == "SELL" and ema5 < ema20:
            direction = "SELL"
    elif regime == "KILL_ZONE":
        if vpoc is None:
            return EntryDecision(False, reason="vpoc_unavailable")
        dist = abs(current_price - vpoc)
        if dist >= SHALLOW_MAGNET:
            return EntryDecision(False, reason="vpoc_too_far")
        if current_price < vpoc and ema5 > ema20:
            direction = "BUY"
        elif current_price > vpoc and ema5 < ema20:
            direction = "SELL"

    if direction is None:
        return EntryDecision(False, reason="no_direction_alignment")

    return EntryDecision(True, direction=direction, reason="all_gates_passed")


# ============================================================
# Stop loss and take profit calculation
# Replicates lines 865-875 in sniper_engine()
# ============================================================
@dataclass
class TradeLevels:
    entry_price: float
    direction: Direction
    hard_sl: float
    hard_tp: float       # 0.0 means no fixed TP (TREND uses trail-only)
    soft_trail_dist: float


def compute_trade_levels(
    *,
    entry_price: float,
    direction: Direction,
    atr: float,
    regime: Regime,
) -> TradeLevels:
    """Computes hard SL, hard TP, and trail distance from ATR."""
    catastrophe_dist = atr * CATASTROPHE_ATR_MULT
    soft_trail = atr * SOFT_TRAIL_ATR_MULT

    if regime == "KILL_ZONE":
        tp_dist = atr * KILLZONE_TP_ATR_MULT
    elif regime == "TREND":
        tp_dist = atr * TREND_TP_ATR_MULT
    else:
        tp_dist = 0.0

    if direction == "BUY":
        hard_sl = entry_price - catastrophe_dist
        hard_tp = entry_price + tp_dist if tp_dist > 0 else 0.0
    else:
        hard_sl = entry_price + catastrophe_dist
        hard_tp = entry_price - tp_dist if tp_dist > 0 else 0.0

    return TradeLevels(
        entry_price=entry_price,
        direction=direction,
        hard_sl=hard_sl,
        hard_tp=hard_tp,
        soft_trail_dist=soft_trail,
    )


# ============================================================
# Stealth trail manager (per-trade lifecycle)
# Replicates threaded_stealth_manager() lines 531-622
# ============================================================
@dataclass
class StealthState:
    """Per-trade trailing-stop state. Created at fill, updated each tick."""
    levels: TradeLevels
    stealth_sl: float       # current trail level
    extreme_price: float    # best price seen so far
    profit_locked: bool = False

    @classmethod
    def initial(cls, levels: TradeLevels) -> "StealthState":
        if levels.direction == "BUY":
            stealth_sl = levels.entry_price - levels.soft_trail_dist
        else:
            stealth_sl = levels.entry_price + levels.soft_trail_dist
        return cls(
            levels=levels,
            stealth_sl=stealth_sl,
            extreme_price=levels.entry_price,
            profit_locked=False,
        )


@dataclass
class StealthOutcome:
    """Result of one stealth tick update."""
    state: StealthState
    closed: bool = False
    exit_reason: str = ""
    exit_price: float = 0.0
    is_win: bool = False


def update_stealth(state: StealthState, bid: float, ask: float) -> StealthOutcome:
    """
    Apply one tick to the stealth manager.
    Returns the new state, plus close info if the trade exited this tick.
    Mirrors the loop in threaded_stealth_manager().
    """
    levels = state.levels
    direction = levels.direction
    entry = levels.entry_price
    commission_offset = entry + COMMISSION_OFFSET if direction == "BUY" else entry - COMMISSION_OFFSET

    # Hard TP check
    tp_hit = False
    if levels.hard_tp != 0.0:
        if direction == "BUY" and bid >= levels.hard_tp:
            tp_hit = True
        elif direction == "SELL" and ask <= levels.hard_tp:
            tp_hit = True

    if direction == "BUY":
        profit_dist = bid - entry
        if profit_dist >= TRAIL_ACTIVATION:
            new_state = StealthState(
                levels=levels,
                stealth_sl=state.stealth_sl,
                extreme_price=state.extreme_price,
                profit_locked=True,
            )
            new_sl = max(bid - TIGHT_TRAIL_DIST, commission_offset)
        else:
            new_state = StealthState(
                levels=levels,
                stealth_sl=state.stealth_sl,
                extreme_price=max(state.extreme_price, bid),
                profit_locked=state.profit_locked,
            )
            new_sl = new_state.extreme_price - levels.soft_trail_dist

        if new_sl > new_state.stealth_sl:
            new_state.stealth_sl = new_sl
        sl_hit = bid <= new_state.stealth_sl
        locked_alpha = new_state.stealth_sl >= commission_offset
        exit_price = bid
    else:
        profit_dist = entry - ask
        if profit_dist >= TRAIL_ACTIVATION:
            new_state = StealthState(
                levels=levels,
                stealth_sl=state.stealth_sl,
                extreme_price=state.extreme_price,
                profit_locked=True,
            )
            new_sl = min(ask + TIGHT_TRAIL_DIST, commission_offset)
        else:
            new_state = StealthState(
                levels=levels,
                stealth_sl=state.stealth_sl,
                extreme_price=min(state.extreme_price, ask),
                profit_locked=state.profit_locked,
            )
            new_sl = new_state.extreme_price + levels.soft_trail_dist

        if new_sl < new_state.stealth_sl:
            new_state.stealth_sl = new_sl
        sl_hit = ask >= new_state.stealth_sl
        locked_alpha = new_state.stealth_sl <= commission_offset
        exit_price = ask

    if tp_hit:
        return StealthOutcome(
            state=new_state, closed=True, exit_reason="tp_hit",
            exit_price=levels.hard_tp, is_win=True,
        )

    if sl_hit:
        is_win = locked_alpha
        return StealthOutcome(
            state=new_state, closed=True,
            exit_reason="sl_hit_with_profit" if is_win else "sl_hit_loss",
            exit_price=new_state.stealth_sl, is_win=is_win,
        )

    return StealthOutcome(state=new_state, closed=False)
'''

from pathlib import Path
Path('ml/v18_logic.py').write_text(V18_LOGIC, encoding='utf-8')
print('Created ml/v18_logic.py')