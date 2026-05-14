# Phase 5.8.2 Summary - Bigger MLP + Frame Stack

**Date:** 2026-05-14
**Cells:** differential_sharpe_with_pressure x 3 seeds x 3 folds = 9 x 500K
**Wallclock:** 132 min
**Status:** Complete. MIXED.

## Configuration

- n_stack: 8
- net_arch: [256, 256, 256] (vs SB3 default)

## Per-cell Sharpes

s0: +0.39, +2.32, +1.96 (light trader, all profitable, undertrading)
s1: +0.24, -6.25 (blowup!), -0.27 (heavy trader, catastrophic)
s2: +0.16, -1.78, +0.33 (mixed)

## Result vs 5.7.5

- Win rate: 49.4% -> 54.6% (best ever)
- Cells positive (all): 5/9 -> 6/9
- Std Sharpe: 2.04 -> 2.52 (worse - bigger MLP amplifies seeds)
- Mean Sharpe: -0.30 -> -0.32 (similar, dragged by -6.25 outlier)

## Diagnosis

Bigger MLP produces real signal (54.6% win rate) but has no risk control.
The -6.25 outlier shows the network learns to double down on losers.

## Action

Phase 5.8.2.5: same architecture, add asymmetric MAE penalty reward.
