# Phase 5.7.5 Summary - Trade-Pressure Reward Validation

**Date:** 2026-05-13
**Cells:** differential_sharpe_with_pressure x 3 seeds x 3 folds = 9 x 500K
**Wallclock:** 63 min
**Status:** Complete. Policy collapse solved. CI straddles zero.

## Per-cell Sharpes

s0 f0..2: -2.007, -3.723, -2.098 (seed 0 bad)
s1 f0..2: -1.073, +2.428, +1.632
s2 f0..2: +0.498, +1.293, +0.359

## Filtered (>=200 trades) Summary

- 9/9 cells passed filter (vs 0/9 without pressure)
- Mean Sharpe -0.299
- Std Sharpe 2.039
- Median Sharpe +0.359
- 95% CI [-1.589, +0.925] - straddles zero
- 6 of 9 cells positive
- Mean win rate 49.4%

## Verdict

Policy collapse SOLVED. Next problem: seed variance.
