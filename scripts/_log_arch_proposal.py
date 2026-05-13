"""
Log the architectural upgrade proposal review to ARIA_FAILURE_LOG.md.

This is not a failure - it's a decision record. Per Principle 2
(Reproducibility), every meaningful project decision must be traceable.
"""
from pathlib import Path

path = Path(r"C:\Aurum_Neural_Edge\docs\ARIA_FAILURE_LOG.md")
content = path.read_text(encoding="utf-8")

entry = """

---

## Decision Record 1: Institutional Architecture Upgrade Proposal (2026-05-13)

### Proposal received
A six-part architectural upgrade was proposed:
  1. Replace MLP policy with LSTM/Transformer
  2. Add order flow features (bid/ask delta, CVD, order book heatmap)
  3. Asymmetric MAE penalty reward function
  4. ZeroMQ shadow-state execution layer
  5. Equity curve circuit breaker + virtual stealth stops
  6. Regime-specific curriculum + sandbox hot-swap retraining

### Architect's analysis
Categorised by feasibility and timing:

KEEP - add to existing roadmap:
  - LSTM policy           -> Phase 5.8 (already in plan)
  - HMM regime in obs     -> Phase 5.7 (already partial)
  - Asymmetric MAE reward -> 5.6.5 candidate if 5.6.4 fails
  - Curriculum learning   -> Phase 5.8 (already in plan)
  - Equity curve breaker  -> Phase 6 (already in scope)
  - Stealth stops         -> Phase 7 (standard practice)

LATER - worth doing but not now:
  - Transformer policy    -> after LSTM proven inadequate
  - Hot-swap retraining   -> Phase 9.5 (post-live)
  - ZeroMQ execution      -> Phase 7 if needed

SKIP - not feasible or not appropriate:
  - Order flow / bid-ask delta / CVD: requires tick-level data with
    order book depth. Project currently has M1 OHLCV only. Implementing
    this requires a separate data infrastructure investment ($200-500/mo
    real-time feed plus historical archive) and was not budgeted.
  - Microsecond syncing: overkill for M15 trading. ARIA is not HFT.

### Why the full proposal was rejected
Implementing six changes simultaneously would violate:
  - Principle 9 (Race Car, Not Sedan): we lose ability to diagnose
    which change helped or hurt
  - Principle 3 (Failure is Data): monolithic rewrites destroy the
    failure-log signal we have been carefully building
  - Principle 4 (Statistical Significance): we just spent 13+ hours of
    compute isolating one variable (reward function). Changing six
    variables and re-testing is not science, it is hope.

### What was kept implicitly
The proposal contains a valid hypothesis: the failure of Phase 5.6.2
to find a skill-producing reward may be due to MLP-on-OHLCV being too
weak an architecture for gold trading, not due to wrong reward design.
This hypothesis is exactly what Phase 5.8 was designed to test (LSTM,
5M timesteps, curriculum, hyperparameter search).

### Decision
Wait for Phase 5.6.4 to complete (~5 PM today, 2026-05-13).
Apply Phase 5.5 statistical machinery to the 18 new cells.
  - If a reward function passes the gate: proceed to Phase 5.7 with
    LSTM + curriculum scheduled for Phase 5.8.
  - If no reward passes: the proposal's hypothesis is supported.
    Fast-track Phase 5.8 architecture upgrade (LSTM + asymmetric MAE
    as a new reward), skip incremental reward-grid-search, and continue.

### Items permanently deferred
Order flow data infrastructure is not on the current roadmap. Would
require:
  - Tick-level data feed subscription
  - 23-year historical tick archive (likely infeasible to acquire)
  - Microsecond-grade processing layer (overkill for M15)
If ARIA passes Phase 8 paper trading on current data, order flow
becomes a possible "ARIA V2" upgrade. Not in scope for V1.

### Status
Decision accepted by project owner. Phase 5.6.4 continues uninterrupted.
"""

if "## Decision Record 1:" not in content:
    path.write_text(content + entry, encoding="utf-8")
    print("Decision Record 1 added to failure log")
else:
    print("Decision Record 1 already present (skipping)")