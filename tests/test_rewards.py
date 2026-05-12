"""
Unit tests for aria/agents/rewards.py
Each reward function gets synthetic inputs and we verify:
  - It returns a finite float (no NaN, no inf)
  - It responds correctly to obvious cases (gain vs loss, regime, etc.)
  - State resets cleanly
"""
import sys
import math
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
from aria.agents.rewards import (
    RewardContext, build_reward, list_rewards, REWARD_REGISTRY
)


def make_ctx(bar_return=0.001, position=1, regime="TREND",
             bars_in_position=5, recent=None, equity=10010.0):
    if recent is None:
        recent = np.array([0.001, -0.0005, 0.0002, 0.0008, -0.0001])
    return RewardContext(
        action=1,
        position=position,
        trade_pnl=0.0,
        step_return=(equity - 10000.0) / 10000.0,
        bar_return=bar_return,
        equity=equity,
        balance=10000.0,
        initial_balance=10000.0,
        recent_returns=recent,
        regime=regime,
        current_step=100,
        bars_in_position=bars_in_position,
        trade_closed=False,
    )


# Build long-ish recent_returns array so window-based rewards have data
long_recent = np.random.default_rng(0).normal(0, 0.0015, 200)

print(f"Testing {len(REWARD_REGISTRY)} reward functions:")
print(f"{'Reward':<25} {'gain':>10} {'loss':>10} {'flat':>10} {'sanity':>10}")
print("-" * 70)

all_passed = True
for name in list_rewards():
    rf = build_reward(name)
    rf.reset()

    # Case 1: gain bar
    r_gain = rf.compute(make_ctx(bar_return=0.002, recent=long_recent))
    # Case 2: loss bar
    rf.reset()
    r_loss = rf.compute(make_ctx(bar_return=-0.002, recent=long_recent))
    # Case 3: flat
    rf.reset()
    r_flat = rf.compute(make_ctx(bar_return=0.0, position=0,
                                 bars_in_position=0, recent=long_recent))

    # Sanity checks
    finite_all = (math.isfinite(r_gain) and math.isfinite(r_loss)
                  and math.isfinite(r_flat))
    monotonic  = r_gain >= r_loss  # gain reward must be >= loss reward

    sanity = "PASS" if (finite_all and monotonic) else "FAIL"
    if sanity == "FAIL":
        all_passed = False

    print(f"{name:<25} {r_gain:>10.5f} {r_loss:>10.5f} {r_flat:>10.5f} {sanity:>10}")

# Specific behavioural assertions
print("\nBehavioural checks:")

# Asymmetric loss: loss should be ~2x the magnitude of equivalent gain
rf = build_reward("asymmetric_loss")
g = rf.compute(make_ctx(bar_return=0.001))
l = rf.compute(make_ctx(bar_return=-0.001))
assert abs(l) > abs(g) * 1.5, f"Asymmetric loss not punishing losses harder: g={g}, l={l}"
print(f"  asymmetric_loss penalises losses 2x  ......  g={g:.5f}  l={l:.5f}  PASS")

# Regime-adapted: TREND should scale up, VOLATILE down
rf = build_reward("regime_adapted")
r_trend    = rf.compute(make_ctx(bar_return=0.001, regime="TREND"))
r_range    = rf.compute(make_ctx(bar_return=0.001, regime="RANGE"))
r_volatile = rf.compute(make_ctx(bar_return=0.001, regime="VOLATILE"))
assert r_trend > r_range > r_volatile, \
    f"Regime scaling wrong: T={r_trend}, R={r_range}, V={r_volatile}"
print(f"  regime_adapted: TREND>RANGE>VOLATILE  ......  PASS")

# Holding time: long-held position should be penalised
rf = build_reward("holding_time_penalty")
short_hold = rf.compute(make_ctx(bar_return=0.0, bars_in_position=4))
long_hold  = rf.compute(make_ctx(bar_return=0.0, bars_in_position=200))
assert long_hold < short_hold, f"Holding penalty not applied: short={short_hold}, long={long_hold}"
print(f"  holding_time_penalty drag with time  ......  short={short_hold:.6f}  long={long_hold:.6f}  PASS")

# Differential Sharpe: state must reset
rf = build_reward("differential_sharpe")
for r in long_recent[:50]:
    rf.compute(make_ctx(bar_return=r))
state_before = (rf.A, rf.B, rf.initialised)
rf.reset()
state_after = (rf.A, rf.B, rf.initialised)
assert state_before != state_after, "DSR reset() did not clear state"
print(f"  differential_sharpe reset() clears state  .  PASS")

print(f"\nALL REWARD TESTS PASSED" if all_passed else "\nSOME REWARDS FAILED SANITY CHECK")