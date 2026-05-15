# DR004 - Undertraining Hypothesis Test (Phase 5.8.5)

**Date:** 2026-05-15
**Status:** Active - experiment in progress.

## Context

After LSTM rejection (DR003), question became: is remaining seed variance fundamental, or artifact of training-budget insufficiency?

Project owner raised undertraining hypothesis:
- MLP[256,256,256]+stack=8 has ~250K parameters
- Rule of thumb: adequate sampling = 10x parameter count = 2.5M minimum
- We have been running 500K (5x under recommended)
- Phase 5.8.2.5 median +0.94 at 9 cells may reflect partial convergence

Architect originally underweighted this confound. Project owner forced reconsideration.

## Counterarguments Considered

Owner also proposed immediate SAC pivot and action masking. Both rejected:
- SAC requires multi-week reimplementation
- Action masking creates train/deploy mismatch

Architect proposed undertraining test as single-variable experiment that resolves the algorithm-vs-budget question cheaply. Both agreed.

## Experimental Design

Phase 5.8.5: same config as 5.8.2.5, 1 seed x 3 folds x 2.5M timesteps = 3 cells, ~3.5h compute.

Decision gate:
- PASS (materially better than 5.8.3 same folds): launch 5x5 at 2.5M
- FAIL (same or worse): SAC experiment in 5.8.6 justified

## Why This Test First

Per Principle 9 (Race Car, Not Sedan): smallest informative experiment first.
- Cost of test: 3.5h compute
- Cost of being wrong (SAC if budget was actually issue): 3 weeks
- Cost of being wrong (more budget if algorithm was actually issue): 3.5h

Asymmetric cost makes budget test the rational first move.

## Status

Experiment running. Verdict expected ~3.5 hours after launch.
