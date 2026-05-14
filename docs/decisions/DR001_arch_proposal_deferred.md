# DR001 - Institutional Architecture Upgrade Proposal Deferred

**Date:** 2026-05-13
**Status:** Decision made. Implementation partial.

## Context

A six-part architectural upgrade was proposed:
1. Replace MLP with LSTM/Transformer
2. Add order flow features (bid/ask delta, CVD, order book heatmap)
3. Asymmetric MAE penalty reward
4. ZeroMQ shadow-state execution layer
5. Equity curve circuit breaker + virtual stealth stops
6. Regime-specific curriculum + sandbox hot-swap retraining

## Decision

Reject the full proposal. Implementing six interacting changes simultaneously
violates Principle 9 (Race Car, Not Sedan) and Principle 4 (Statistical
Significance). We cannot diagnose which change helped or hurt if everything
changes at once.

## Disposition of each item

KEEP - in roadmap:
- LSTM policy: Phase 5.8.3
- HMM regime in obs: Phase 5.7 (done)
- Asymmetric MAE reward: Phase 5.8.2.5 (in progress)
- Curriculum learning: Phase 5.8
- Equity curve breaker: Phase 6
- Stealth stops: Phase 7

LATER - worth doing but not now:
- Transformer policy: after LSTM proven inadequate
- Hot-swap retraining: Phase 9.5 (post-live)
- ZeroMQ execution: Phase 7 if needed

SKIP - not feasible:
- Order flow data: requires tick-level Level 2 feed not in budget
- Microsecond syncing: overkill for M15/H1 trading

## Status of implementation as of 2026-05-14

- Asymmetric MAE penalty: implemented as `differential_sharpe_pressure_mae`,
  currently being validated in Phase 5.8.2.5.
- LSTM: deferred until 5.8.2.5 verdict.
- All other items deferred per original plan.
