"""
ARIA V1 - Closing documentation.

Writes:
  - Finding 14 (Phase 6.0/6.1/6.2 forensic sequence) -> ARIA_FAILURE_LOG.md
  - DR007 (ARIA V1 directional track formally closed)
  - Updates docs/handoff.md to the closed state

Idempotent. Pure stdlib. Run without venv.
"""
from pathlib import Path

DOCS = Path(r"C:\Aurum_Neural_Edge\docs")
DECISIONS = DOCS / "decisions"
DECISIONS.mkdir(parents=True, exist_ok=True)

FINDING_14 = """

## Finding 14: Phase 6.0-6.2 - Forensic Sequence, No Directional Edge, V1 Closed

**Date:** 2026-05-16
**Phase:** 6.0, 6.0-AUDIT, 6.1, 6.2
**Status:** Closed - DECISIVE. Closes the ARIA V1 directional track entirely.

### Purpose

After the RL-sprint track closed (DR005/006), the prerequisite question
was finally asked: does extractable directional predictive structure
exist in the 32 features AT ALL, independent of RL? Answered with fast
supervised models (LightGBM/XGBoost/logistic) and a forensic control
ladder, near-zero compute.

### The forensic sequence (each step caught an artifact)

1. **Phase 6.0 (first run): INVALID.** A price-column auto-detect bug
   selected 'h1_return' instead of 'h1_close'; dividing returns-by-returns
   produced infinities, dropna() destroyed 138,622 of 138,861 rows. The
   harness emitted "VERDICT: NULL" on 239 rows. Caught immediately - a
   verdict on degenerate input is not a finding. A hard input-validity
   guard (abort if usable rows < 50,000) was added so this class of bug
   can never silently produce a verdict again.

2. **Phase 6.0 v2: implausibly strong.** With the price column fixed,
   directional AUC ~0.74, every conditional cell STABLE+. Flagged as a
   leakage alarm, NOT a discovery - 0.74 on liquid H1 gold contradicts
   decades of market-efficiency evidence. Base rate says leak, not alpha.

3. **Phase 6.0-AUDIT: pipeline clean, signal partially survives.**
   Shuffled-target control = 0.4993 (clean - no train/test
   contamination). Lagging features 1 bar + 24-bar embargo: AUC
   0.74 -> 0.71 (barely moved). Removing close-derived features:
   AUC -> 0.557. Conclusion: the headline number was inflated by
   price-derived contemporaneous structure; a smaller residual
   (0.557) was an UNCONFIRMED macro candidate.

4. **Phase 6.1: the 0.557 candidate FALSIFIED.** Pure non-price
   features only (DXY ROCs, US10Y ROCs, time, session): AUC = 0.5022,
   shuffle control 0.5060 - exactly chance. The 0.557 was residual
   price mean-reversion bleeding through ADX/regime, not macro alpha.
   Cost-aware P&L: gross +0.24 bp/trade, NET -2.24 bp/trade after
   ~0.39 USD/oz friction. 0/5 folds net-positive. THIS IS THE
   QUANTITATIVE EXPLANATION for why every RL agent traded and lost:
   the only directional structure is mean reversion ~1/10th the size
   of the spread.

5. **Phase 6.2 (final): low-turnover re-test, same artifact re-tripped.**
   Tested 1d/3d/5d horizons. Pure-macro AUC = 0.51/0.50/0.51 at every
   horizon (chance), shuffle clean (~0.49). Full-feature AUC 0.76/0.62/
   0.59 with apparently large +48/+43/+55 bp NET - but this is the
   SAME price-block mean-reversion leak: a 1-bar feature lag is
   insufficient when the prediction horizon is 24+ bars, so lagged
   price features remain contemporaneous with the forward window.
   Signal magnitude scales INVERSELY with horizon (0.76->0.59), the
   fingerprint of a mean-reversion artifact, not macro edge (which
   would strengthen with horizon). Rejected as artifact, not banked.

### Architect self-critique (recorded per Principle 1)

The leak-prone contemporaneous framing was re-introduced by the
architect THREE times (6.0 v2, and the framing underlying 6.2). The
forensic controls (shuffle / purity / cost / horizon-scaling) caught
it every time, which validates the methodology - but a lead architect
repeatedly re-introducing the same bug class under result-pressure is
itself a finding. It is recorded here rather than buried. The
safeguard going forward: no green number is trusted until it survives
the full shuffle+purity+cost gauntlet.

### Definitive conclusion

Pure-macro directional AUC ~= 0.50 at EVERY tested horizon (4h, 1d,
3d, 5d) with clean shuffle controls. The only price-derived structure
is short-horizon mean reversion that does NOT survive realistic costs.
There is no directional edge in H1 + the current 32 features that
survives contact with a spread. Forensically verified four ways.

### Consequence

ARIA V1 directional research track CLOSED (DR007). Not an algorithm
problem (RL, SAC irrelevant). Not undertraining. Not architecture.
The information content of H1 OHLCV + daily macro is empirically
insufficient for a cost-surviving directional edge.
"""

DR007 = """# DR007 - ARIA V1 Directional Track Closed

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
"""

HANDOFF = """# Latest Session Handoff Prompt

Paste this into the next working session as your first message.

---

ARIA V1 IS CLOSED (DR007). Directional research track terminated on a
forensically-audited negative result.

Final evidence: ~170 RL agents (no edge), 5x budget (overfitting not
undertraining), LSTM (worse), and a supervised forensic ladder
(Phase 6.0-6.2): pipeline verified clean (shuffle=0.4993), pure-macro
directional AUC ~0.50 at 4h/1d/3d/5d, only structure is mean reversion
that nets -2.24bp/trade after costs. The +48bp seen at 1d in Phase 6.2
was the same price-block mean-reversion leak (1-bar lag insufficient
for 24-bar horizon), rejected as artifact, not banked.

Records complete: Findings 1-14, DR001-DR007. DR007 is the closing
decision and contains the full evidence base + what a credible V2-class
re-test would require (NOT recommended on current evidence).

Strategic decision is OWNER + MENTOR, not architect: V2
(microstructure/tick, months, data cost) OR stop. Both legitimate.
Owner pre-accepted the negative outcome (DR006).

Do NOT propose new H1/daily directional experiments - that question is
exhausted and the answer is documented. If continuing, the only honest
direction is a scoped ARIA V2 (different information, not different
model).

Durable assets: the experiment/statistics/forensic infrastructure and
the full auditable research trail. These transfer to any future effort.
"""

fl = DOCS / "ARIA_FAILURE_LOG.md"
if fl.exists():
    c = fl.read_text(encoding="utf-8")
    if "## Finding 14:" not in c:
        fl.write_text(c + FINDING_14, encoding="utf-8")
        print("Appended Finding 14 to ARIA_FAILURE_LOG.md")
    else:
        print("Finding 14 already present - skipped")
else:
    print(f"WARN: {fl} not found")

p = DECISIONS / "DR007_aria_v1_closed.md"
if not p.exists():
    p.write_text(DR007, encoding="utf-8")
    print(f"Created DR007: {p}")
else:
    print(f"DR007 already exists - skipped: {p}")

hp = DOCS / "handoff.md"
hp.write_text(HANDOFF, encoding="utf-8")
print(f"Updated {hp}")

print("\nARIA V1 closing documentation complete.")