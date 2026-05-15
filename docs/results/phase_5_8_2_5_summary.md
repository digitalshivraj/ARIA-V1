# Phase 5.8.2.5 Summary - Asymmetric MAE Penalty

**Date:** 2026-05-14
**Cells:** 9 x 500K timesteps
**Wallclock:** 134 min
**Status:** Partial pass (3 of 5 gate criteria)

## Per-cell Sharpes

s0: +0.40, +1.69, -2.07 (trades 1358, 635, 27)
s1: +2.27, +2.25, +0.36 (trades 945, 43, 233)
s2: -0.52, -2.12, +1.47 (trades 53, 1210, 221)

## Filtered Result

- 6/9 cells passed filter
- Mean Sharpe +0.68 (first positive panel mean)
- Median Sharpe +0.94 (highest ever)
- Std Sharpe 1.56 (lowest ever)
- 95% CI [-0.55, +1.68] straddles zero
- 5 of 6 cells positive

## Action

Phase 5.8.3: scale to 5 seeds x 5 folds.
