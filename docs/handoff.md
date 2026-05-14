# Latest Session Handoff Prompt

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
