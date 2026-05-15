# Phase 5.8.4 Summary - LSTM REJECTED

**Date:** 2026-05-15
**Cells:** 6 x 500K timesteps
**Wallclock:** 365 min (6.08h)
**Status:** LSTM REJECTED

## Per-cell Sharpes

s0 f0: +2.37 (798 trades)
s0 f1: -4.54 (1975 trades) - catastrophic overtrade
s0 f2: +1.26 (1141 trades)
s1 f0: -0.42 (1 trade) - frozen
s1 f1: +0.43 (1244 trades)
s1 f2: -1.88 (1 trade) - frozen

## Head-to-Head vs MLP subset

- Mean Sharpe: LSTM -0.46 vs MLP +0.82
- Std Sharpe: LSTM 3.05 vs MLP 1.65
- Win rate: LSTM 33.2% vs MLP 46.3%
- Worst: LSTM -4.54 vs MLP -2.07

## Verdict

LSTM rejected. See DR003. MLP[256,256,256]+stack=8 remains best architecture.

## Action

Phase 5.8.5: training budget ablation on PROVEN MLP baseline.
