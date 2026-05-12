"""
Verifies ml/v18_logic.py produces decisions matching V18's live logic.
"""
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
from v18_logic import (
    MAX_SESSION_LOSS, TRAIL_ACTIVATION, TIGHT_TRAIL_DIST, POST_TRADE_COOLDOWN,
    SHALLOW_MAGNET, MAX_SPREAD_ALLOWED, HMM_MIN_CONFIDENCE,
    CIRCUIT_BREAKER_LOSSES, CIRCUIT_BREAKER_PAUSE,
    is_rollover_dead_zone, session_loss_breached,
    CircuitBreakerState, evaluate_entry, compute_trade_levels,
    StealthState, update_stealth,
)

print("=" * 60)
print("Phase 2.2 - V18 Logic Verification")
print("=" * 60)

failed = 0


def check(label, ok, details=""):
    global failed
    status = "OK     " if ok else "FAILED "
    print(f"  [{status}] {label}" + (f"  ({details})" if details else ""))
    if not ok:
        failed += 1


# Test 1: Configuration constants
print("\n[Test 1] Configuration constants match V18 source")
check("MAX_SESSION_LOSS = 90.00", MAX_SESSION_LOSS == 90.00)
check("TRAIL_ACTIVATION = 2.50", TRAIL_ACTIVATION == 2.50)
check("TIGHT_TRAIL_DIST = 0.50", TIGHT_TRAIL_DIST == 0.50)
check("POST_TRADE_COOLDOWN = 360", POST_TRADE_COOLDOWN == 360)
check("SHALLOW_MAGNET = 5.00", SHALLOW_MAGNET == 5.00)
check("MAX_SPREAD_ALLOWED = 3.00", MAX_SPREAD_ALLOWED == 3.00)
check("HMM_MIN_CONFIDENCE = 0.60", HMM_MIN_CONFIDENCE == 0.60)
check("CIRCUIT_BREAKER_LOSSES = 3", CIRCUIT_BREAKER_LOSSES == 3)
check("CIRCUIT_BREAKER_PAUSE = 2700", CIRCUIT_BREAKER_PAUSE == 2700)

# Test 2: Rollover hours
print("\n[Test 2] Rollover dead zone")
ny = ZoneInfo("America/New_York")
def t(h, m=0):
    return datetime(2026, 5, 7, h, m, tzinfo=ny)

check("16:30 NY allowed", not is_rollover_dead_zone(t(16, 30)))
check("16:45 NY blocked", is_rollover_dead_zone(t(16, 45)))
check("17:30 NY blocked", is_rollover_dead_zone(t(17, 30)))
check("18:00 NY allowed", not is_rollover_dead_zone(t(18, 0)))
check("19:00 NY blocked", is_rollover_dead_zone(t(19, 0)))
check("20:30 NY blocked", is_rollover_dead_zone(t(20, 30)))
check("21:00 NY allowed", not is_rollover_dead_zone(t(21, 0)))
check("09:30 NY allowed", not is_rollover_dead_zone(t(9, 30)))

# Test 3: Session loss
print("\n[Test 3] Session loss breach")
check("PnL -50 not breached", not session_loss_breached(-50.0))
check("PnL -89.99 not breached", not session_loss_breached(-89.99))
check("PnL -90.00 breached", session_loss_breached(-90.0))
check("PnL -100 breached", session_loss_breached(-100.0))

# Test 4: Circuit breaker
print("\n[Test 4] Circuit breaker state machine")
cb = CircuitBreakerState()
ts = 1000.0

cb.record_outcome(False, ts)
check("After 1 loss: not paused", not cb.is_paused(ts))
check("After 1 loss: count = 1", cb.consecutive_losses == 1)

cb.record_outcome(False, ts + 60)
check("After 2 losses: not paused", not cb.is_paused(ts + 60))

tripped = cb.record_outcome(False, ts + 120)
check("3rd loss trips breaker", tripped)
check("After trip: paused", cb.is_paused(ts + 120))
check("Counter resets to 0 on trip", cb.consecutive_losses == 0)

check("Still paused at +30 min", cb.is_paused(ts + 120 + 30 * 60))
check("Released at +46 min", not cb.is_paused(ts + 120 + 46 * 60))

cb2 = CircuitBreakerState()
cb2.record_outcome(False, ts)
cb2.record_outcome(False, ts + 60)
cb2.record_outcome(True, ts + 120)
check("Win resets loss counter", cb2.consecutive_losses == 0)

# Test 5: Entry gates
print("\n[Test 5] Entry gates")

def base_entry(**overrides):
    defaults = dict(
        now_ny=t(10, 0), session_pnl=0.0,
        cb_state=CircuitBreakerState(), current_ts=10000.0, last_trade_ts=0.0,
        spread=2.0, open_positions=0, regime="KILL_ZONE",
        hmm_confidence=0.75, ofi_clear=True,
        h1_direction="BUY", ema5=4500.0, ema20=4499.0,
        current_price=4499.0, vpoc=4500.0,
    )
    defaults.update(overrides)
    return evaluate_entry(**defaults)

check("Session loss blocks entry", not base_entry(session_pnl=-95.0).can_trade)
check("Rollover blocks entry", not base_entry(now_ny=t(19, 30)).can_trade)
check("Wide spread blocks entry", not base_entry(spread=5.0).can_trade)
check("Position cap blocks entry", not base_entry(open_positions=1).can_trade)
check("Low HMM confidence blocks entry", not base_entry(hmm_confidence=0.5).can_trade)
check("VOID regime blocks entry", not base_entry(regime="VOID").can_trade)
check("OFI wall blocks entry", not base_entry(ofi_clear=False).can_trade)

result = base_entry(current_ts=100.0, last_trade_ts=0.0)
check("Cooldown blocks entry", not result.can_trade)
check("Cooldown reports remaining", result.cooldown_remaining_sec > 0)

result = base_entry(regime="KILL_ZONE", current_price=4499.0, vpoc=4500.0,
                    ema5=4500.0, ema20=4499.0)
check("KILL_ZONE bull setup -> BUY", result.can_trade and result.direction == "BUY")

result = base_entry(regime="KILL_ZONE", current_price=4501.0, vpoc=4500.0,
                    ema5=4499.0, ema20=4500.0)
check("KILL_ZONE bear setup -> SELL", result.can_trade and result.direction == "SELL")

result = base_entry(regime="KILL_ZONE", current_price=4510.0, vpoc=4500.0)
check("KILL_ZONE far from VPOC blocks", not result.can_trade)

result = base_entry(regime="TREND", h1_direction="BUY",
                    ema5=4501.0, ema20=4500.0)
check("TREND bull H1+EMA -> BUY", result.can_trade and result.direction == "BUY")

result = base_entry(regime="TREND", h1_direction="SELL",
                    ema5=4499.0, ema20=4500.0)
check("TREND bear H1+EMA -> SELL", result.can_trade and result.direction == "SELL")

result = base_entry(regime="TREND", h1_direction="BUY",
                    ema5=4499.0, ema20=4500.0)
check("TREND H1+EMA conflict blocks", not result.can_trade)

result = base_entry()
check("All gates pass", result.can_trade)

# Test 6: Trade levels
print("\n[Test 6] Trade levels")

levels = compute_trade_levels(entry_price=4500.0, direction="BUY",
                              atr=2.0, regime="KILL_ZONE")
check("KZ BUY hard_sl = entry - ATR*3", abs(levels.hard_sl - (4500.0 - 6.0)) < 1e-10,
      f"got {levels.hard_sl}")
check("KZ BUY hard_tp = entry + ATR*2.5", abs(levels.hard_tp - (4500.0 + 5.0)) < 1e-10,
      f"got {levels.hard_tp}")
check("KZ BUY soft_trail = ATR*1.5", abs(levels.soft_trail_dist - 3.0) < 1e-10)

levels = compute_trade_levels(entry_price=4500.0, direction="SELL",
                              atr=2.0, regime="KILL_ZONE")
check("KZ SELL hard_sl = entry + ATR*3", abs(levels.hard_sl - 4506.0) < 1e-10)
check("KZ SELL hard_tp = entry - ATR*2.5", abs(levels.hard_tp - 4495.0) < 1e-10)

levels = compute_trade_levels(entry_price=4500.0, direction="BUY",
                              atr=2.0, regime="TREND")
check("TREND BUY hard_tp = entry + ATR*4", abs(levels.hard_tp - 4508.0) < 1e-10)

# Test 7: Stealth manager
print("\n[Test 7] Stealth manager")

levels = compute_trade_levels(entry_price=4500.0, direction="BUY",
                              atr=2.0, regime="KILL_ZONE")
state = StealthState.initial(levels)
check("Initial trail BUY = entry - 3", abs(state.stealth_sl - 4497.0) < 1e-10)
check("Initial profit_locked = False", state.profit_locked == False)

out = update_stealth(state, bid=4501.5, ask=4502.0)
check("Trail follows extreme upward", out.state.stealth_sl > 4497.0)
check("Not closed yet", not out.closed)

out = update_stealth(out.state, bid=4503.0, ask=4503.5)
check("Profit lock activates at +2.5", out.state.profit_locked == True)
check("Tight trail = bid - 0.5",
      abs(out.state.stealth_sl - 4502.5) < 1e-10, f"got {out.state.stealth_sl}")

levels_tp = compute_trade_levels(entry_price=4500.0, direction="BUY",
                                 atr=2.0, regime="KILL_ZONE")
state_tp = StealthState.initial(levels_tp)
out = update_stealth(state_tp, bid=4506.0, ask=4506.5)
check("Hard TP triggers exit", out.closed and out.exit_reason == "tp_hit")
check("TP exit is a win", out.is_win)

state_sl = StealthState.initial(levels_tp)
out = update_stealth(state_sl, bid=4490.0, ask=4490.5)
check("SL hit triggers exit", out.closed and "sl_hit" in out.exit_reason)
check("SL hit pre-lock = loss", not out.is_win)

state_p = StealthState.initial(levels_tp)
out1 = update_stealth(state_p, bid=4503.0, ask=4503.5)
out2 = update_stealth(out1.state, bid=4502.4, ask=4502.9)
check("Locked-then-SL = win", out2.closed and out2.is_win)

levels_s = compute_trade_levels(entry_price=4500.0, direction="SELL",
                                atr=2.0, regime="KILL_ZONE")
state_s = StealthState.initial(levels_s)
check("SELL initial trail = entry + 3", abs(state_s.stealth_sl - 4503.0) < 1e-10)

out = update_stealth(state_s, bid=4496.5, ask=4497.0)
check("SELL profit_lock at -2.5", out.state.profit_locked)
check("SELL tight trail = ask + 0.5",
      abs(out.state.stealth_sl - 4497.5) < 1e-10, f"got {out.state.stealth_sl}")

print("\n" + "=" * 60)
if failed == 0:
    print("ALL TESTS PASSED - v18_logic matches V18 behavior")
else:
    print(f"FAILED: {failed} test(s) did not pass")
    sys.exit(1)
print("=" * 60)