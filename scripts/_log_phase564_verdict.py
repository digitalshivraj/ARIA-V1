"""
Log Finding 10 (Phase 5.6.4 verdict) and the Phase 5.8 pivot plan.
"""
from pathlib import Path

path = Path(r"C:\Aurum_Neural_Edge\docs\ARIA_FAILURE_LOG.md")
content = path.read_text(encoding="utf-8")

entry = """

---

## Finding 10: Phase 5.6.4 Confirms Architecture, Not Reward, Is The Bottleneck (2026-05-13)

### What we measured
Phase 5.6.4 retrained the two surviving rewards from Phase 5.6.2
(differential_sharpe, holding_time_penalty) at 2,000,000 timesteps -
4x the budget of Phase 5.6.2.

18 cells, 8.31 hours wallclock, all status=ok.

### Result
| reward                | cells_>=200_trades | mean_sharpe | CI |
|-----------------------|--------------------|--------------|----|
| differential_sharpe   | 0 of 9             | n/a          | -- |
| holding_time_penalty  | 3 of 9             | -1.94        | [-2.39, -1.45] |

Per-cell behaviour:
  differential_sharpe trade counts:  [1,13,1,1,1,1,3,1,1]
  holding_time_penalty trade counts: [1,1,1,1,1,1,4486,3996,4064]

### Interpretation
- differential_sharpe COLLAPSED at 2M steps from 274 trades/cell to
  1 trade/cell. Additional training made the policy MORE inactive,
  not less. The reward gradient teaches "do nothing" as the safest
  local optimum.
- holding_time_penalty bifurcated: 6 cells froze (1 trade each), 3
  cells (seed 2 only) spammed 4000+ trades to dodge the hold penalty,
  losing on most.

### What this proves cumulatively
Across Phase 5.6.2 (63 cells, 500K each) and Phase 5.6.4 (18 cells,
2M each) we have trained 81 PPO agents covering 7 reward formulations,
3 seeds, 3 folds, and a 4x training budget range.

NONE produced statistically significant trading skill in cells where
the agent was actually trading (>=200 trades). The failure modes are
consistent across reward and seed: the policy collapses to either
"do nothing" or "spam-trade".

The reward function is NOT the bottleneck. Decision Record 1's
hypothesis is supported: MLP policy on OHLCV-derived features is
empirically too weak to learn gold M15 trading.

### Phase 5.6 closure
Phase 5.6 (reward function comparison) is closed. Further reward
grid-search would not be scientifically informative. The remaining
unexplored reward designs (asymmetric MAE penalty, regime-conditional
reward) cannot save an underpowered policy.

### Phase 5.7 deferral
Phase 5.7 (realistic simulation) is deferred. There is no benefit to
upgrading the simulator until we have a policy architecture capable
of learning on the current simulator.

### Phase 5.8 promotion (Architecture Pivot)
Phase 5.8 is promoted to the next active phase. Revised scope:
  1. Replace MLP with LSTM (stable-baselines3-contrib RecurrentPPO)
  2. Implement asymmetric MAE penalty reward (Decision Record 1 item)
  3. Implement action-sparsity penalty as default shaping
  4. Train at 5M timesteps, 5 seeds, 5 folds (Phase 5 gate compliant)
  5. Total compute: 25 cells x ~70 min = ~30 hours (one weekend)

Decision gate on Phase 5.8:
  - PASS: Sharpe CI > 0 AND >=200 trades AND >=3 of 5 folds positive
    -> proceed to Phase 5.7 with a validated agent
  - FAIL: ARIA on M15 OHLCV is empirically infeasible
    -> hard stop, redesign requires alternative data or alternative
       timeframe; order flow becomes ARIA V2 scope.
"""

if "## Finding 10:" not in content:
    path.write_text(content + entry, encoding="utf-8")
    print("Finding 10 added")
else:
    print("Finding 10 already present (skipping)")