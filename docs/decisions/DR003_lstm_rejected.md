# DR003 - LSTM Architecture Rejected

**Date:** 2026-05-15
**Status:** Final - LSTM removed from roadmap.

## Context

After Phase 5.8.3 partial signal (62% positive, median +0.29, CI straddles zero), architect recommended LSTM via sb3_contrib.RecurrentPPO. Hypothesis: recurrent network reduces PPO seed variance.

## Empirical Result

Phase 5.8.4 smoke gate (2 seeds x 3 folds x 500K) LSTM WORSE on every metric:
- Mean Sharpe -0.46 vs MLP +0.82
- Std Sharpe 3.05 vs MLP 1.65 (variance +85%)
- Win rate 33.2% vs MLP 46.3%
- Worst cell -4.54 vs MLP -2.07

## Diagnosis

Architect was wrong. Mechanisms: (1) more params + same budget = more underfit; (2) LSTM seed init affects recurrent state - larger variance space; (3) 500K is more severe undertraining for LSTM; (4) sparse asymmetric reward + recurrent gradients = poor credit assignment.

## Decision

LSTM rejected. May be reconsidered ONLY if training budget reaches 2.5M+ AND reward gives denser gradient AND MLP at full budget still has unaddressable variance.

## Architect's Self-Critique

Real architectural error. Per Principle 1 (Truth Over Comfort), update plan and move on rather than defending prior call. User correctly raised that on-policy brittleness + sparse penalty + insufficient budget produces exactly the bimodal failure we saw.

## What Replaces LSTM

Phase 5.8.5: training budget ablation at 2.5M on proven MLP baseline.
