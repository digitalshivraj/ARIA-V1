# ARIA V1 Developer Log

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
- **Project root:** `C:\Aurum_Neural_Edge\`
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
