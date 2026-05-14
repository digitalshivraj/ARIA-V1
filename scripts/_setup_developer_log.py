"""
Phase 5.8.2.5 housekeeping - bootstrap the DEVELOPER_LOG structure.

Creates docs/decisions/, docs/results/, docs/handoff.md, and a master
DEVELOPER_LOG.md that indexes everything. Decouples project memory
from any single conversation thread.

Idempotent: re-running this script will not overwrite existing files.
"""
from pathlib import Path
from datetime import datetime

DOCS = Path(r"C:\Aurum_Neural_Edge\docs")
DECISIONS = DOCS / "decisions"
RESULTS = DOCS / "results"

DECISIONS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
DEVELOPER_LOG = """# ARIA V1 Developer Log

This is the master index. Read this first when resuming the project.

## Purpose

The working conversation thread is volatile - it can be lost, archived, or
hit context limits. This log captures everything a future maintainer
(human or assistant) would need to resume work without the original chat.

## Document Map

| Document | Purpose |
|---|---|
| `ARIA_PHILOSOPHY.md` | 10 binding principles. Re-read before big decisions. |
| `ARIA_PHASE5_DESIGN.md` | Detailed Phase 5 plan with milestones. |
| `ARIA_SUCCESS_CRITERIA.md` | Measurable gates per phase. Non-negotiable. |
| `ARIA_FAILURE_LOG.md` | 10 findings + decision records. Every negative result lives here. |
| `decisions/` | One file per major architectural decision. Stable references. |
| `results/` | Phase-by-phase summary tables. Quick lookup for past runs. |
| `handoff.md` | The single sentence to paste into the next working session. |

## Quick Status

- **Latest phase:** 5.8.2.5 (Asymmetric MAE penalty, running)
- **Latest commit:** see `git log --oneline -1`
- **Project root:** `C:\\Aurum_Neural_Edge\\`
- **Python env:** `aria_env` (Python 3.11.9)
- **Repository:** https://github.com/digitalshivraj/ARIA-V1

## How to use this log

When starting a new working session:
1. Paste the contents of `handoff.md` as your first message.
2. The next session will know exactly where you are.

When making a major decision:
1. Decide in the chat.
2. Write a new file in `decisions/DR###_<short_name>.md`.
3. Update `handoff.md` if the decision changes what's running next.

When finishing a phase:
1. Write `results/phase_<X_Y_Z>_summary.md` with the per-cell numbers.
2. Update `ARIA_FAILURE_LOG.md` with the finding.
"""

p = DOCS / "DEVELOPER_LOG.md"
if not p.exists():
    p.write_text(DEVELOPER_LOG, encoding="utf-8")
    print(f"Created {p}")
else:
    print(f"Skipped (exists): {p}")

# ---------------------------------------------------------------------
HANDOFF = """# Latest Session Handoff Prompt

Paste this into the next working session as your first message.

---

Continuing ARIA V1. Phase 5.8.2.5 running (asymmetric MAE penalty, same
architecture as 5.8.2: stack=8, MLP[256,256,256], reward
`differential_sharpe_pressure_mae`, 9 cells, ~120 min compute).

Latest commit: see `git log --oneline -1`.

State of the project:
- Phase 5.7.5 solved policy collapse via trade-pressure reward (9/9 cells trading)
- Phase 5.8.1 (frame stacking + small MLP) failed - signal dilution
- Phase 5.8.2 (frame stacking + MLP[256,256,256]) produced 54.6% win rate
  but had a -6.25 Sharpe blowup in seed 1 fold 1
- Phase 5.8.2.5 is testing if asymmetric MAE penalty fixes the blowup

If 5.8.2.5 passes (mean Sharpe > 0, no cell < -3.0, all cells trading):
  - Fix DXY/US10Y z-score drift leak (next)
  - Build YAML launcher + DEVELOPER_LOG structure (next)
  - Move to Phase 5.9 (final reward refinements)

If 5.8.2.5 fails:
  - Escalate to Phase 5.8.3 (LSTM via sb3_contrib.RecurrentPPO)

Read `docs/DEVELOPER_LOG.md` for the full document map.
"""

p = DOCS / "handoff.md"
if not p.exists():
    p.write_text(HANDOFF, encoding="utf-8")
    print(f"Created {p}")
else:
    print(f"Skipped (exists): {p}")

# ---------------------------------------------------------------------
DR001 = """# DR001 - Institutional Architecture Upgrade Proposal Deferred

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
"""

p = DECISIONS / "DR001_arch_proposal_deferred.md"
if not p.exists():
    p.write_text(DR001, encoding="utf-8")
    print(f"Created {p}")
else:
    print(f"Skipped (exists): {p}")

# ---------------------------------------------------------------------
DR002 = """# DR002 - Trade-Pressure Reward Solves Policy Collapse

**Date:** 2026-05-13
**Status:** Implemented. Locked baseline as of 2026-05-14.

## Context

Across Phase 5.6.2, 5.6.4, 5.7.4 (81 trained agents over 7 reward formulations,
3 seeds, 3 folds, 4x training budget range), no PPO agent learned to trade
meaningfully. Failure mode was consistent: policy collapse to inaction
(0-1 trades per test fold).

## Diagnosis

The differential Sharpe reward, paired with realistic commission costs,
produces a structural bias against trading:
- Every trade pays $0.07 + slippage upfront (certain small loss)
- Differential Sharpe denominator becomes unstable at low trade counts
- Holding flat = zero variance = high (Sharpe undefined / safe zero)

PPO correctly learns "don't trade ever" because the reward gradient says
trading is net-negative on average.

## Fix

Add a per-step bonus of 0.002 for any non-HOLD action. Calibrated to
offset ~30% of per-trade cost. A randomly-losing trade is still net-negative.
A trade with even tiny alpha is net-positive.

Implementation: `DifferentialSharpeWithPressure` in `aria/agents/rewards.py`.

## Verification

Phase 5.7.5 ran the new reward at 9 cells (3 seeds x 3 folds, 500K timesteps):
- All 9 cells trading 1,200-1,800 trades each (vs 0-1 before)
- Median Sharpe +0.36
- Mean Sharpe -0.30 with std 2.04
- 6 of 9 cells positive

## Outstanding issues this fix did NOT solve

- High seed variance (std Sharpe = 2.04). Solved in Phase 5.8.x.
- Mean Sharpe still slightly negative due to commission drag.

## Status

This reward is now the locked baseline for all subsequent experiments.
Future variants (e.g. `differential_sharpe_pressure_mae`) build on top
of this mechanism.
"""

p = DECISIONS / "DR002_trade_pressure_reward.md"
if not p.exists():
    p.write_text(DR002, encoding="utf-8")
    print(f"Created {p}")
else:
    print(f"Skipped (exists): {p}")

# ---------------------------------------------------------------------
# Phase result summaries
phase_summaries = {
    "phase_5_6_2_summary.md": """# Phase 5.6.2 Summary - Reward Function Screening

**Date:** 2026-05-12
**Cells:** 7 rewards x 3 seeds x 3 folds = 63 cells x 500K timesteps
**Wallclock:** 5.43 + 2.13 hrs (initial + resume after fix)
**Status:** Complete. All 7 rewards eliminated post-filtering.

## Raw Top Result

asymmetric_loss: mean Sharpe +0.47 with mean trades = 49

## Filtered Result (>=200 trades per cell)

- asymmetric_loss: 1/9 cells survived filter (phantom winner)
- 5 rewards: trade suppression OR overtrading collapse
- 2 survivors for Phase 5.6.4: differential_sharpe, holding_time_penalty

## Lesson

Means lie. Filter cells by behavioural floor before declaring a winner.
""",

    "phase_5_7_5_summary.md": """# Phase 5.7.5 Summary - Trade-Pressure Reward Validation

**Date:** 2026-05-13
**Cells:** differential_sharpe_with_pressure x 3 seeds x 3 folds = 9 x 500K
**Wallclock:** 63 min
**Status:** Complete. Policy collapse solved. CI straddles zero.

## Per-cell Sharpes

s0 f0..2: -2.007, -3.723, -2.098 (seed 0 bad)
s1 f0..2: -1.073, +2.428, +1.632
s2 f0..2: +0.498, +1.293, +0.359

## Filtered (>=200 trades) Summary

- 9/9 cells passed filter (vs 0/9 without pressure)
- Mean Sharpe -0.299
- Std Sharpe 2.039
- Median Sharpe +0.359
- 95% CI [-1.589, +0.925] - straddles zero
- 6 of 9 cells positive
- Mean win rate 49.4%

## Verdict

Policy collapse SOLVED. Next problem: seed variance.
""",

    "phase_5_8_1_summary.md": """# Phase 5.8.1 Summary - Frame Stacking (Small MLP)

**Date:** 2026-05-14
**Cells:** differential_sharpe_with_pressure x 3 seeds x 3 folds = 9 x 500K
**Wallclock:** 75 min
**Status:** Complete. FAILED.

## Configuration

- n_stack: 8 (vs 1 in 5.7.5)
- net_arch: SB3 default [64, 64]

## Result vs 5.7.5

- Std Sharpe: 2.04 -> 2.32 (worse)
- Mean Sharpe: -0.30 -> -0.72 (worse)
- Mean Trades: 1579 -> 498 (cut by 68%)
- Cells trading: 9/9 -> 7/9 (regression)

## Diagnosis

Signal dilution. Increasing input dimensionality (35 -> 280) without
increasing network capacity dilutes the gradient signal across the same
weights. Frame stacking needs proportionally bigger network.

## Action

Phase 5.8.2: same stacking, bigger MLP [256, 256, 256].
""",

    "phase_5_8_2_summary.md": """# Phase 5.8.2 Summary - Bigger MLP + Frame Stack

**Date:** 2026-05-14
**Cells:** differential_sharpe_with_pressure x 3 seeds x 3 folds = 9 x 500K
**Wallclock:** 132 min
**Status:** Complete. MIXED.

## Configuration

- n_stack: 8
- net_arch: [256, 256, 256] (vs SB3 default)

## Per-cell Sharpes

s0: +0.39, +2.32, +1.96 (light trader, all profitable, undertrading)
s1: +0.24, -6.25 (blowup!), -0.27 (heavy trader, catastrophic)
s2: +0.16, -1.78, +0.33 (mixed)

## Result vs 5.7.5

- Win rate: 49.4% -> 54.6% (best ever)
- Cells positive (all): 5/9 -> 6/9
- Std Sharpe: 2.04 -> 2.52 (worse - bigger MLP amplifies seeds)
- Mean Sharpe: -0.30 -> -0.32 (similar, dragged by -6.25 outlier)

## Diagnosis

Bigger MLP produces real signal (54.6% win rate) but has no risk control.
The -6.25 outlier shows the network learns to double down on losers.

## Action

Phase 5.8.2.5: same architecture, add asymmetric MAE penalty reward.
""",
}

for fname, body in phase_summaries.items():
    p = RESULTS / fname
    if not p.exists():
        p.write_text(body, encoding="utf-8")
        print(f"Created {p}")
    else:
        print(f"Skipped (exists): {p}")

print("\nDEVELOPER_LOG structure bootstrapped.")
print("Next step: commit + push, then keep waiting for Phase 5.8.2.5 to finish.")