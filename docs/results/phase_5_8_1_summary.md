# Phase 5.8.1 Summary - Frame Stacking (Small MLP)

**Date:** 2026-05-14
**Cells:** differential_sharpe_with_pressure x 3 seeds x 3 folds = 9 x 500K
**Wallclock:** 75 min
**Status:** Complete. FAILED.

## Configuration

- n_stack: 8 (vs 1 in 5.7.5)
- net_arch: SB3 default [64, 64]

## Result vs 5.7.5

- Std Sharpe: 2.04 -> 2.32 (worse)
- Mean Sharpe: -0.30 -> -0.72 (worse)
- Mean Trades: 1579 -> 498 (cut by 68%)
- Cells trading: 9/9 -> 7/9 (regression)

## Diagnosis

Signal dilution. Increasing input dimensionality (35 -> 280) without
increasing network capacity dilutes the gradient signal across the same
weights. Frame stacking needs proportionally bigger network.

## Action

Phase 5.8.2: same stacking, bigger MLP [256, 256, 256].
