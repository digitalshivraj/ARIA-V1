# Phase 5.6.2 Summary - Reward Function Screening

**Date:** 2026-05-12
**Cells:** 7 rewards x 3 seeds x 3 folds = 63 cells x 500K timesteps
**Wallclock:** 5.43 + 2.13 hrs (initial + resume after fix)
**Status:** Complete. All 7 rewards eliminated post-filtering.

## Raw Top Result

asymmetric_loss: mean Sharpe +0.47 with mean trades = 49

## Filtered Result (>=200 trades per cell)

- asymmetric_loss: 1/9 cells survived filter (phantom winner)
- 5 rewards: trade suppression OR overtrading collapse
- 2 survivors for Phase 5.6.4: differential_sharpe, holding_time_penalty

## Lesson

Means lie. Filter cells by behavioural floor before declaring a winner.
