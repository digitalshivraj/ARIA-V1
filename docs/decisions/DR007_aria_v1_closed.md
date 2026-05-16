# DR007 - ARIA V1 Directional Track Closed

**Date:** 2026-05-16
**Status:** FINAL. Binding. Closes ARIA V1.
**Author:** Lead Architect (acting CEO mandate), on a fully
forensically-audited evidence base, with prior owner consent (DR006).

## Decision

The ARIA V1 directional research track is CLOSED. No further RL,
supervised, architecture, reward, budget, or horizon experiments on
H1 OHLCV + the current macro feature set will be run.

## Complete Evidence Base

- 7 reward functions, ~170 RL agents, 6 RL phases: no edge (DR005).
- 5x training budget: overfitting, not undertraining (Finding 13).
- LSTM: worse than MLP on every metric (DR003).
- Supervised forensic ladder (Finding 14):
  - Pipeline verified clean (shuffle control = 0.4993).
  - Pure-macro directional AUC ~0.50 at 4h, 1d, 3d, 5d horizons.
  - Only price-derived structure = mean reversion.
  - Cost-aware P&L: gross +0.24bp, NET -2.24bp/trade. 0/5 folds.
  - Mean-reversion artifact re-tripped at low turnover and rejected.

The conclusion is consistent across four independent methodologies
(RL, supervised pooled, supervised conditional, cost-aware P&L) and
four horizons. This is among the most rigorously established negative
results a retail-scale quant effort can produce.

## What Is Empirically Excluded

- All RL algorithms incl. SAC (optimise execution of a non-existent
  post-cost signal).
- Bigger models / longer training / ensembles (amplify a sub-cost ghost).
- More same-kind features (indicators, daily-resolution macro ROCs).
- Every holding horizon from 4 hours to 5 days.

## What Is NOT Excluded (documented for a fully informed decision;
## NOT recommended on current evidence)

A genuinely different, properly-controlled re-test could in principle
still find structure. To be credible it would require ALL of:
  1. Horizon-aware feature lagging: feature row must be fully realised
     strictly before the forward window opens (lag >= horizon, not 1 bar).
  2. Walk-forward P&L (not AUC) as the primary metric from the start,
     with non-overlapping trades and realistic costs.
  3. An expanded, genuinely exogenous macro set: real (not nominal)
     yields, MOVE index, VIX, gold/silver ratio, ETF/COMEX flows -
     sourced as separate series, not derived from gold price.
  4. A clean shuffle + purity gauntlet applied BEFORE any result is
     believed.
This is effectively ARIA V2 scope, not a V1 patch. It is recorded so
the closure is evidence-based, not fatigue-based. It is explicitly
NOT recommended on the current evidence - pure-macro is chance at
every horizon, which makes (3) a low-probability bet.

## Strategic Decision Space (owner + mentor, not architect)

- **V2 (microstructure/tick):** different information (order flow,
  sub-minute), different cost structure. Months of work, real data
  feed cost. Highest residual probability of a genuine edge but
  highest cost. The honest long-horizon option.
- **Stop:** accept the negative result. Legitimate, non-failure.
  The durable assets (infrastructure, methodology, the forensic
  discipline that caught four artifacts) transfer to any future effort.

## Durable Assets Produced

- Crash-resilient experiment harness; full trade-logging DB; bootstrap
  CI / IC / walk-forward statistics; forensic control ladder
  (shuffle/purity/cost/horizon) that demonstrably catches leakage.
- A complete, auditable research trail: 14 findings, 7 decision records,
  including the architect's own documented errors.
- A trustworthy negative result - the thing 95% of retail quant
  projects never reach, and the reason they lose money live.
