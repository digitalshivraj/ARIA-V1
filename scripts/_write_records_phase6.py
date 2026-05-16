"""
Phase 6.0 strategic-pivot documentation.

Writes:
  - Finding 13 (Phase 5.8.5 overfitting verdict) appended to ARIA_FAILURE_LOG.md
  - DR005 (5.8.5 verdict + RL-sprint track closed)
  - DR006 (strategic pivot to predictive-research track; pre-committed verdict logic)
  - Updates docs/handoff.md

Idempotent. Pure stdlib. Run without venv.
"""
from pathlib import Path

DOCS = Path(r"C:\Aurum_Neural_Edge\docs")
DECISIONS = DOCS / "decisions"
DECISIONS.mkdir(parents=True, exist_ok=True)

FINDING_13 = """

## Finding 13: Phase 5.8.5 - Undertraining Ruled Out, Overfitting Confirmed (DECISIVE)

**Date:** 2026-05-15
**Phase:** 5.8.5
**Status:** Closed - decisive. Closes the entire RL-sprint track (Phase 5.8.x).

### Context

Phase 5.8.3 (25-cell gate) showed the Phase 5.8.2.5 signal (median +0.94 at
N=9) regressed toward zero at N=25 (median +0.29, CI [-1.24, +0.64]). Two
explanations remained: (a) the architecture cannot resolve the signal, or
(b) 500K timesteps is undertraining a ~250K-parameter network. Project owner
raised (b) forcefully; DR004 framed the budget-ablation test to settle it.

### Method

Best configuration (MLP[256,256,256] + stack=8 + MAE-penalty reward),
1 seed x 3 folds, trained at 2.5M timesteps (5x the 500K baseline).

### Result

Every fold degraded. Catastrophically.

| Fold | 500K Sharpe | 2.5M Sharpe | Trades 500K -> 2.5M |
|---|---|---|---|
| 0 | +0.40 | -0.14 | 1358 -> 1241 |
| 1 | +1.69 | -2.98 | 635 -> 1749 |
| 2 | -2.07 | -3.17 | 27 -> 557 |
| Mean | +0.01 | -2.09 | - |

5x training made the agent trade ~2x more and lose substantially more
out-of-sample. This is the textbook overfitting signature: more capacity
to fit the training fold produced more capacity to fail the test fold.

### Diagnosis

Undertraining is conclusively NOT the cause. Combined with 5.8.3 (signal
regressed toward zero as N grew) the picture is coherent and unambiguous:
the apparent edge was variance around a true edge of approximately zero.
Model-free PPO on H1 OHLCV + the macro features tested does not extract a
robust, generalising edge at detectable scale.

### Action

RL-sprint track (Phase 5.8.x) FROZEN. No further PPO/LSTM/architecture/
budget tuning - the report already proves more capacity = more overfit.
Project pivots to a predictive-research track. See DR005, DR006.
"""

DR005 = """# DR005 - Phase 5.8.5 Verdict: RL-Sprint Track Closed

**Date:** 2026-05-15
**Status:** Final. Binding.
**Author:** Lead Architect (acting CEO mandate)

## Decision

The RL-sprint research track (Phase 5.6 through 5.8.5) is formally CLOSED.

## Evidence Base

Three independent results, mutually consistent:

1. **5.8.3** - apparent signal regressed toward zero as sample size grew
   from 9 to 25 cells (median +0.94 -> +0.29, CI straddles zero).
2. **5.8.4** - LSTM (more sophisticated architecture) was worse on every
   metric; variance +85%. More architecture did not help.
3. **5.8.5** - 5x training budget made generalisation dramatically worse
   (mean Sharpe +0.01 -> -2.09). Classic overfitting. Undertraining ruled out.

## What Is Now Empirically Excluded

- Reward function (10 variants tested; best still fails out-of-sample)
- Network architecture (small/large MLP, frame-stacking, LSTM)
- Training budget (5x made it worse, not better)
- Small-sample luck (signal did not survive scaling)

No cheap RL variable remains. SAC is explicitly deprioritised: it changes
the policy optimiser, not the information content of the state. If the
state is empty or non-stationary, SAC optimises noise more efficiently.

## What This Does NOT Conclude

It does NOT conclude that gold is unpredictable, nor that the project is
over. It concludes that *this method on this representation of this data*
has no detectable edge. Whether predictive structure exists in the
features at all is a separate, untested question - addressed by DR006.

## Consequence

All further work proceeds on the predictive-research track (DR006).
PPO code is preserved (reusable for an execution layer later) but no
further PPO edge-discovery experiments will be run.
"""

DR006 = """# DR006 - Strategic Pivot: Predictive-Research Track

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
"""

HANDOFF = """# Latest Session Handoff Prompt

Paste this into the next working session as your first message.

---

Continuing ARIA V1. RL-SPRINT TRACK CLOSED (DR005). Phase 5.8.5 was
decisive: 5x training made generalisation dramatically worse
(mean Sharpe +0.01 -> -2.09) = overfitting confirmed, undertraining
ruled out. Combined with 5.8.3 (signal regressed to zero at N=25) and
5.8.4 (LSTM worse), model-free PPO on H1 OHLCV + macro has no detectable
edge. SAC deprioritised (changes optimiser, not state information).

PIVOT (DR006): predictive-research track opened. Next = Phase 6.0
Predictive Information Existence Test. Supervised models (LogReg,
LightGBM, XGBoost) on existing 32 features + existing walk-forward folds.
Targets: 4h return direction, 4h magnitude bucket, 8h realised vol -
each pooled AND conditioned on regime + session. Primary metric:
walk-forward IC stability. Near-zero compute (~minutes).

Pre-committed verdict logic in DR006: STRONG / CONDITIONAL /
VOLATILITY-ONLY / NULL. Owner has explicitly accepted NULL (no signal)
as a valid reportable outcome - do NOT tune it away.

Records written: Finding 13, DR005, DR006. Latest commit: see git log -1.
Phase 6.0 harness: scripts/run_phase60_predictive_test.py (built, ready
to run). Run it, then analyse with the pre-committed verdict logic.

Do NOT start RL experiments. Do NOT add new features yet. Do NOT build
the latent autoencoder yet - all gated by Phase 6.0 outcome.
"""

# --- write Finding 13 ---
fl = DOCS / "ARIA_FAILURE_LOG.md"
if fl.exists():
    c = fl.read_text(encoding="utf-8")
    if "## Finding 13:" not in c:
        fl.write_text(c + FINDING_13, encoding="utf-8")
        print("Appended Finding 13 to ARIA_FAILURE_LOG.md")
    else:
        print("Finding 13 already present - skipped")
else:
    print(f"WARN: {fl} not found")

for path, body, name in [
    (DECISIONS / "DR005_rl_sprint_track_closed.md", DR005, "DR005"),
    (DECISIONS / "DR006_predictive_research_pivot.md", DR006, "DR006"),
]:
    if not path.exists():
        path.write_text(body, encoding="utf-8")
        print(f"Created {name}: {path}")
    else:
        print(f"{name} already exists - skipped: {path}")

hp = DOCS / "handoff.md"
hp.write_text(HANDOFF, encoding="utf-8")
print(f"Updated {hp}")

print("\nDocumentation pivot complete.")