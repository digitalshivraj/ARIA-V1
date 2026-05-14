# DR002 - Trade-Pressure Reward Solves Policy Collapse

**Date:** 2026-05-13
**Status:** Implemented. Locked baseline as of 2026-05-14.

## Context

Across Phase 5.6.2, 5.6.4, 5.7.4 (81 trained agents over 7 reward formulations,
3 seeds, 3 folds, 4x training budget range), no PPO agent learned to trade
meaningfully. Failure mode was consistent: policy collapse to inaction
(0-1 trades per test fold).

## Diagnosis

The differential Sharpe reward, paired with realistic commission costs,
produces a structural bias against trading:
- Every trade pays $0.07 + slippage upfront (certain small loss)
- Differential Sharpe denominator becomes unstable at low trade counts
- Holding flat = zero variance = high (Sharpe undefined / safe zero)

PPO correctly learns "don't trade ever" because the reward gradient says
trading is net-negative on average.

## Fix

Add a per-step bonus of 0.002 for any non-HOLD action. Calibrated to
offset ~30% of per-trade cost. A randomly-losing trade is still net-negative.
A trade with even tiny alpha is net-positive.

Implementation: `DifferentialSharpeWithPressure` in `aria/agents/rewards.py`.

## Verification

Phase 5.7.5 ran the new reward at 9 cells (3 seeds x 3 folds, 500K timesteps):
- All 9 cells trading 1,200-1,800 trades each (vs 0-1 before)
- Median Sharpe +0.36
- Mean Sharpe -0.30 with std 2.04
- 6 of 9 cells positive

## Outstanding issues this fix did NOT solve

- High seed variance (std Sharpe = 2.04). Solved in Phase 5.8.x.
- Mean Sharpe still slightly negative due to commission drag.

## Status

This reward is now the locked baseline for all subsequent experiments.
Future variants (e.g. `differential_sharpe_pressure_mae`) build on top
of this mechanism.
