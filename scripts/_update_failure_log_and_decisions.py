"""
Phase 5.8.5 housekeeping - update docs with findings 11+12 and DR003+DR004.

Idempotent: re-running will not duplicate content if already present.
"""
from pathlib import Path

DOCS = Path(r"C:\Aurum_Neural_Edge\docs")
DECISIONS = DOCS / "decisions"
RESULTS = DOCS / "results"

# Finding 11
finding_11 = """

## Finding 11: Phase 5.8.3 5-Seed Gate Check - Partial Signal Buried Under Catastrophic Seeds

**Date:** 2026-05-15
**Phase:** 5.8.3
**Status:** Open - addressed by Phase 5.8.5 hypothesis test

### Context

Phase 5.8.2.5 (3 seeds x 3 folds, MAE penalty + MLP[256,256,256] + stack=8) showed promising signal: median filtered Sharpe +0.94, 5/6 filtered cells positive, std Sharpe 1.56. Scaled to 5 seeds x 5 folds (25 cells) as the Phase 5 gate check.

### Result

At N=25, the signal weakened: 16/25 cells trading meaningfully, 10/16 filtered cells positive (62%), median filtered Sharpe +0.29 (was +0.94 at N=9), mean filtered -0.27, std 1.98, CI [-1.24, +0.64] straddles zero, worst cell -4.39, 4 catastrophic cells (< -2.5) dragged the mean, 0/5 folds positive on average.

### Pattern Recognition

Seed variance dominates (seed 1 mean +0.32 vs seed 3 mean -1.43). Fold 3 (2021 COVID year) hardest: 2/5 seeds positive. Bad cells were NOT undertrading - they traded and lost (wrong direction).

### Hypothesis

Either (a) architecture cannot find consistent edge in this feature space, OR (b) 500K timesteps is undertraining for 250K-param network.

### Action

Phase 5.8.5: budget ablation at 2.5M timesteps to test hypothesis (b).
"""

finding_12 = """

## Finding 12: Phase 5.8.4 LSTM Rejected

**Date:** 2026-05-15
**Phase:** 5.8.4
**Status:** Closed - LSTM removed from roadmap

### Context

After 5.8.3 partial-signal result, architect proposed LSTM (RecurrentPPO) as next architecture. Hypothesis: recurrent network reduces seed variance.

### Result

Smoke gate at 2 seeds x 3 folds = 6 cells. 6.08 hours wallclock. Head-to-head with same MLP subset:

- Mean Sharpe: LSTM -0.46 vs MLP +0.82
- Std Sharpe: LSTM 3.05 vs MLP 1.65 (variance INCREASED 85%)
- Win rate: LSTM 33.2% vs MLP 46.3%
- Worst cell: LSTM -4.54 vs MLP -2.07

LSTM worse on every dimension.

### Why LSTM Failed

1. More parameters with same training budget = more underfit per parameter
2. LSTM seed init affects recurrent state in addition to weights - larger variance space
3. 500K steps is more severe undertraining for LSTM than MLP
4. MAE penalty alignment with causal action is poorer through hidden state

Seed 1 cells split between freeze (1 trade) and overtrade (1244+). Classic on-policy brittleness signature.

### Lesson

More parameters and sophisticated architecture are not free. Without proportional training budget, they amplify seed variance instead of reducing it.

### Action

LSTM removed from roadmap. MLP[256,256,256]+stack=8+MAE penalty remains best architecture.
"""

FAILURE_LOG = DOCS / "ARIA_FAILURE_LOG.md"
if FAILURE_LOG.exists():
    content = FAILURE_LOG.read_text(encoding="utf-8")
    appended = []
    if "## Finding 11:" not in content:
        content += finding_11
        appended.append("Finding 11")
    if "## Finding 12:" not in content:
        content += finding_12
        appended.append("Finding 12")
    if appended:
        FAILURE_LOG.write_text(content, encoding="utf-8")
        print(f"Appended to ARIA_FAILURE_LOG.md: {', '.join(appended)}")
    else:
        print("ARIA_FAILURE_LOG.md: findings 11+12 already present")
else:
    print(f"WARN: {FAILURE_LOG} not found")

# DR003
DR003 = """# DR003 - LSTM Architecture Rejected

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
"""

dr003_path = DECISIONS / "DR003_lstm_rejected.md"
if not dr003_path.exists():
    dr003_path.write_text(DR003, encoding="utf-8")
    print(f"Created {dr003_path}")
else:
    print(f"Skipped (exists): {dr003_path}")

# DR004
DR004 = """# DR004 - Undertraining Hypothesis Test (Phase 5.8.5)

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
"""

dr004_path = DECISIONS / "DR004_undertraining_hypothesis.md"
if not dr004_path.exists():
    dr004_path.write_text(DR004, encoding="utf-8")
    print(f"Created {dr004_path}")
else:
    print(f"Skipped (exists): {dr004_path}")

# Phase result summaries
summary_5825 = """# Phase 5.8.2.5 Summary - Asymmetric MAE Penalty

**Date:** 2026-05-14
**Cells:** 9 x 500K timesteps
**Wallclock:** 134 min
**Status:** Partial pass (3 of 5 gate criteria)

## Per-cell Sharpes

s0: +0.40, +1.69, -2.07 (trades 1358, 635, 27)
s1: +2.27, +2.25, +0.36 (trades 945, 43, 233)
s2: -0.52, -2.12, +1.47 (trades 53, 1210, 221)

## Filtered Result

- 6/9 cells passed filter
- Mean Sharpe +0.68 (first positive panel mean)
- Median Sharpe +0.94 (highest ever)
- Std Sharpe 1.56 (lowest ever)
- 95% CI [-0.55, +1.68] straddles zero
- 5 of 6 cells positive

## Action

Phase 5.8.3: scale to 5 seeds x 5 folds.
"""

summary_583 = """# Phase 5.8.3 Summary - 5x5 Gate Check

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
"""

summary_584 = """# Phase 5.8.4 Summary - LSTM REJECTED

**Date:** 2026-05-15
**Cells:** 6 x 500K timesteps
**Wallclock:** 365 min (6.08h)
**Status:** LSTM REJECTED

## Per-cell Sharpes

s0 f0: +2.37 (798 trades)
s0 f1: -4.54 (1975 trades) - catastrophic overtrade
s0 f2: +1.26 (1141 trades)
s1 f0: -0.42 (1 trade) - frozen
s1 f1: +0.43 (1244 trades)
s1 f2: -1.88 (1 trade) - frozen

## Head-to-Head vs MLP subset

- Mean Sharpe: LSTM -0.46 vs MLP +0.82
- Std Sharpe: LSTM 3.05 vs MLP 1.65
- Win rate: LSTM 33.2% vs MLP 46.3%
- Worst: LSTM -4.54 vs MLP -2.07

## Verdict

LSTM rejected. See DR003. MLP[256,256,256]+stack=8 remains best architecture.

## Action

Phase 5.8.5: training budget ablation on PROVEN MLP baseline.
"""

for fname, body in [
    ("phase_5_8_2_5_summary.md", summary_5825),
    ("phase_5_8_3_summary.md", summary_583),
    ("phase_5_8_4_summary.md", summary_584),
]:
    p = RESULTS / fname
    if not p.exists():
        p.write_text(body, encoding="utf-8")
        print(f"Created {p}")
    else:
        print(f"Skipped (exists): {p}")

# Update handoff
HANDOFF = """# Latest Session Handoff Prompt

Paste this into the next working session as your first message.

---

Continuing ARIA V1. Phase 5.8.5 running (training budget ablation at 2.5M timesteps, MLP[256,256,256]+stack=8+MAE penalty, 1 seed x 3 folds, ~3.5h compute). Launched 2026-05-15 15:47.

State after Phase 5.8.4:
- Phase 5.8.3 (5x5 at 500K): partial signal, 62% positive, median +0.29, CI [-1.24, +0.64]
- Phase 5.8.4 LSTM REJECTED: worse on every metric
- Best architecture: MLP[256,256,256]+stack=8+MAE penalty (5.8.2.5/5.8.3)
- Open: is variance fundamental, or 500K undertraining?

If 5.8.5 passes (materially better than 5.8.3):
  - Phase 5.8.5b: 5x5 at 2.5M (~24h overnight)
  - If gate passes -> Phase 5.7.5.alpha (broker abstraction) -> 5.9

If 5.8.5 fails (same or worse):
  - Phase 5.8.6: SAC experiment justified
  - Project replanning moment

See docs/DEVELOPER_LOG.md for document map.
DR003: LSTM rejection. DR004: undertraining hypothesis test.
"""

handoff_path = DOCS / "handoff.md"
handoff_path.write_text(HANDOFF, encoding="utf-8")
print(f"Updated {handoff_path}")

print("\nDocumentation update complete.")
print("Next: when 5.8.5 finishes (~19:15), run scripts/analyze_phase585.py")