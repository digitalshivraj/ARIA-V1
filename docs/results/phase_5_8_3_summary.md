# Phase 5.8.3 Summary - 5x5 Gate Check

**Date:** 2026-05-15
**Cells:** 25 x 500K timesteps
**Wallclock:** 552 min (9.2h)
**Status:** Gate NOT passed

## Per-cell Sharpes Grid

fold      0      1      2      3      4
seed 0  +0.40  +1.69  -2.07  -0.96  +0.34
seed 1  +2.27  +2.25  +0.36  -0.73  -2.55
seed 2  -0.52  -2.12  +1.47  +0.24  -0.32
seed 3  -4.39  +0.06  +0.85  -3.74  +0.07
seed 4  +1.89  -3.90  -1.94  +0.66  -0.03

## Filtered Result

- 16/25 trading meaningfully
- 10/16 positive (62%)
- Mean Sharpe -0.27, Median +0.29
- 95% CI [-1.24, +0.64] straddles zero
- Worst cell -4.39

## Verdict

Signal at N=9 did not survive at N=25. Either undertraining or fundamental variance. See DR004.

## Action

Phase 5.8.5: budget ablation test before further architectural changes.
