# DR006 - Strategic Pivot: Predictive-Research Track

**Date:** 2026-05-15
**Status:** Active. Governs all subsequent work.
**Author:** Lead Architect (acting CEO mandate), informed by external
mentor review and project-owner consent.

## Context

External review (experienced quant mentor) plus the architect's own
analysis converged on one missed question: the project spent five days
asking "can RL learn to trade this?" but never asked the prerequisite
"does extractable predictive structure exist in these features at all?"

RL is the most expensive, highest-variance way to answer a question a
gradient-boosted tree answers in minutes. This should have been Phase 1.

## Decision

Open a predictive-research track. First experiment: Phase 6.0,
Predictive Information Existence Test.

## Phase 6.0 Design (binding)

Hypothesis: do the 32 features contain ANY statistically robust,
walk-forward-stable predictive information about future gold behaviour
(directional, magnitude, volatility - pooled OR conditional)?

- Reuse exact existing walk-forward folds and the 2024+ held-out boundary.
- Targets: future 4h return direction; future 4h return magnitude bucket;
  future 8h realised volatility. Each also evaluated conditioned on
  regime (TREND/RANGE/VOLATILE) and session (Asian/London/NY).
- Models: Logistic Regression (linear baseline), LightGBM, XGBoost.
  No deep learning - this is a fast interpretable signal-existence check.
- Metrics: ROC-AUC, Information Coefficient (rank corr pred vs realised),
  calibration, and WALK-FORWARD IC STABILITY (primary metric - does IC
  survive out-of-sample or decay to zero like the RL Sharpe did).
- SHAP / feature importance to identify which features carry signal.

## Pre-Committed Verdict Logic (binding - cannot be revised post-hoc)

- STRONG: pooled IC stable and >0 out-of-sample on any target ->
  predictive structure exists; RL failure was architectural ->
  rebuild as supervised-edge + RL-execution (mentor Layer 1/2).
- CONDITIONAL: pooled IC ~ 0 but regime/session-conditioned IC stable
  and >0 -> edge is conditional; redesign around conditional models.
- VOLATILITY-ONLY: direction unpredictable but volatility predictable ->
  no directional alpha; vol/risk-timing product possible; strategic
  decision required.
- NULL: pooled AND conditional AND volatility IC all ~ 0 and unstable
  out-of-sample -> H1 + current features is empty. ARIA V1 closed.
  Decision becomes microstructure/tick (V2) or stop.

Project owner has explicitly accepted that NULL is a possible and valid
outcome and that it will be reported, not tuned away. This consent is
the load-bearing commitment that keeps Phase 6.0 honest.

## Correction Applied to Mentor's Proposal

Mentor proposed "pooled directional AUC < 0.53 -> stop". Rejected as the
sole rule: it risks a FALSE NEGATIVE because trading edge is frequently
conditional (regime/session) or in magnitude/tails, not pooled direction.
The multi-target conditional verdict logic above is the safe replacement.

## What Is Explicitly NOT Being Done Yet

- No latent-state autoencoder (premature; gated by Phase 6.0 outcome).
- No new macro features yet (real yields, MOVE, VIX, gold/silver) -
  would confound the test of whether CURRENT features have signal.
- No contrastive learning (fashionable, unsupported by our evidence;
  same error class as the LSTM mistake).
- No SAC.

## Cost

~1 day hands-on. Near-zero compute (trees on 138K x 32 train in
seconds). Cheapest decisive experiment in project history.
