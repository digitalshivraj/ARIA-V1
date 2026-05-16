# ARIA — Failure Log
## Every Failure Documented

This document records every failed experiment. Failures are data.
A project without a failure log is a project lying to itself.

---

## Failure 1: Baseline PPO (2026-05-12)

### What we tried
Train single PPO agent on all 472K bars of 2003-2022 data,
100K timesteps, default hyperparameters.

### Why we thought it would work
Standard PPO baseline approach commonly used in RL literature.

### What happened
- Agent took only 1 trade in 47K test bars
- -16.44% return on test data
- Sharpe ratio: -107.5

### Why it failed
- 100K steps is far too few for financial RL (need 5M+)
- Reward signal too sparse (only realized PnL)
- No incentive to explore trading actions
- Agent learned safest action = HOLD

### Lesson learned
Financial RL needs vastly more training, denser rewards, and exploration
incentives. Standard RL benchmarks are not representative.

---

## Failure 2: Per-Regime Filtered Training (2026-05-12)

### What we tried
Filter training data by regime label (TREND, RANGE, VOLATILE bars only),
train one agent per regime on its filtered data.

### Why we thought it would work
Specialized agents should excel in their specific regime.

### What happened
- TREND: -15.69%
- RANGE: -15.08%
- VOLATILE: -16.21%
- All failed

### Why it failed
Filtering by regime creates discontinuous price series. A trade opened
on filtered bar N closes on filtered bar N+1, which in reality may be
days apart. PnL calculations are wrong. Agent learns from broken data.

### Lesson learned
Regime specialization must happen WITHIN a continuous data stream,
not by filtering. Regime label goes into observation, but training
data stays continuous.

---

## Failure 3: Continuous Training With Mode Collapse (2026-05-12)

### What we tried
Train three agents on full continuous data with different random seeds.

### What happened
First evaluation: TREND and RANGE agents only used BUY action,
never SELL. VOLATILE used both. Result: +4.09% on test
(luck due to gold bull market trend).

### Why it failed
- 500K steps still too few
- High entropy didn't fix BUY/SELL imbalance
- Agents collapsed to dominant action
- Result was unearned (long-bias in bull market)

### Lesson learned
+4.09% looked good but was not skill — it was lucky long-bias in a
bull market regime. Always check action distribution, not just returns.
A profitable agent that only uses one action is broken.

---

## Failure 4: Anti-Bias Reward Patching (2026-05-12)

### What we tried
Add small positive reward (+0.0001) per SELL action to fight long bias.
Add holding time penalty.

### What happened
- TREND flipped to mostly SELL (7934 SELL vs 836 BUY)
- 19,157 total trades
- -15.01% return
- Commission costs destroyed profitability

### Why it failed
Reactive reward patching. The +0.0001 SELL bonus has no connection to
whether selling was correct — agents just learned to sell more to
collect free reward points.

### Lesson learned
Reward function changes must be principled, not reactive. Patching
specific behaviors creates new pathologies. Reward must reflect what
we actually want (risk-adjusted returns), not engineer specific actions.

---

## Failure 5: Higher Entropy Coefficient (2026-05-12)

### What we tried
Increase PPO entropy coefficient from 0.01 to 0.05 to encourage
exploration.

### What happened
- TREND collapsed to all SELL
- RANGE collapsed to all BUY
- VOLATILE used BUY and HOLD only
- -8.23% return

### Why it failed
Higher entropy makes exploration more random, not more strategic.
The agents are still trying to maximize a poorly designed reward.

### Lesson learned
Exploration parameters don't fix bad reward design. The problem isn't
that agents won't explore — it's that there's nothing meaningful to
explore toward.

---

## Meta-Lessons from Today

1. **Trial-and-error on reward functions is a death spiral.**
   Each change creates new pathologies. Stop and design properly.

2. **No visibility = no progress.**
   We spent hours iterating without ever logging what the agents
   were actually doing trade by trade.

3. **Single-seed evaluation is meaningless.**
   Every result we have could be statistical noise.

4. **"It worked" needs definition before training.**
   We never wrote down what success looks like.

5. **Time spent on diagnostics is never wasted.**
   Time spent on more training without diagnostics always is.


---

## Finding 6: Baseline Comparison on Jan 2024 Slice (2026-05-12)

### What we measured
First honest apples-to-apples comparison through the logger.
Same 2000-bar slice (Jan 1 to Jan 31, 2024), same env, same costs.

### Results
| Agent | Return | Trades | WinRate |
|---|---|---|---|
| do_nothing | 0.00% | 0 | - |
| random | +0.14% | 643 | 47.1% |
| buy_and_hold | -0.21% | 1 | 0% |
| ma_crossover | -0.98% | 44 | 18.2% |
| ppo_trend (yesterday) | +0.21% | 1* | 100% |

*Single forced-close at end of run, not skill.

### Lessons
1. Jan 2024 was a chop month for gold; B&H lost, MA cross got
   whipsawed at 18.2% win rate (V18 territory).
2. Our trained PPO 'trend' agent's +0.21% is a single-trade fluke,
   not edge - without the logger we would have called it a win.
3. No agent we have today beats the random baseline on this slice.
4. One slice = one data point. We need many slices, bootstrap CIs,
   and multi-month evaluation before any agent claim is valid.

### Implication
Phase 5.5 is doing its job: showing us reality. We will not pretend
this is anything other than what it is. Phase 5.8 must produce agents
that beat random with statistical significance over multiple folds.


---

## Finding 7: Statistical Tests Reveal Yesterday's Numbers Were Meaningless (2026-05-12)

### What we measured
Applied bootstrap CIs, Sharpe significance tests (Lo 2002 + PSR), and
pairwise PnL comparison tests with multiple-comparison correction to
the same Jan 2024 baseline data we used in Step 2.

### Headline numbers (random baseline)
- Sharpe point estimate: 0.755
- Sharpe 95% CI: [-6.113, +7.623]
- Sharpe p-value (Lo 2002): 0.8293
- Mean trade PnL: $0.022 with 95% CI [-$0.173, +$0.232]

### What this proves
The reported Sharpe 0.755 is statistically indistinguishable from zero
- and from arbitrarily negative values like -6. Without the CI we would
have been tempted to think random had a positive edge. With the CI, we
see the truth: 1949 bars of single-month data cannot support any claim.

### Confirmed by pairwise tests
- random vs buy_and_hold:   p_boot = 1.000  -> no difference
- random vs do_nothing:     p_boot = 1.000  -> no difference
- random vs ma_crossover:   p_boot = 0.001  -> random is STATISTICALLY BETTER

The MA crossover, a real strategy, performs measurably worse than random
trading on Jan 2024 gold M15 - significant even after Benjamini-Hochberg
multiple-comparison correction. This confirms the V18 lesson at a level
no one can argue with.

### Implication for Phase 5
Per ARIA_SUCCESS_CRITERIA.md, the Phase 5 final gate requires:
  - Sharpe 95% CI lower bound > 0
  - Beats random with p < 0.01 after correction
  - Stable across 5+ walk-forward folds

We now have the machinery to measure all of these. Any future training
run we evaluate must pass this gate before we touch live capital.

### The hardest truth
None of the agents we trained yesterday could pass these tests. Their
Sharpe CIs would also cross zero on a 1-month slice. Reporting their
returns as if they were skill, without these tests, would have been
self-deception - exactly the failure mode V18 fell into.

Phase 5.5 fixed this.


---

## Milestone: Phase 5.6.1 Framework Complete (2026-05-12)

### What was built
- 7 pluggable reward functions: raw_return, differential_sharpe,
  sortino_rolling, risk_adjusted, asymmetric_loss, holding_time_penalty,
  regime_adapted (aria/agents/rewards.py).
- Refactored ARIATradingEnv to accept any RewardFunction; legacy
  shaping preserved only when default RawReturnReward is used.
- Expanding-window walk-forward splitter with 5 folds 2018..2022,
  2024+ held out (aria/diagnostics/walk_forward.py).
- Experiment runner with (reward x seed x fold) cell registry and
  cross-cell statistical aggregation (aria/experiments/runner.py).
- Dry-run mode that substitutes RandomAgent for training to verify
  harness mechanics without burning compute.

### Verification
Six-cell dry run (3 rewards x 1 seed x 2 folds) completed in 70 seconds.
All cells status=ok. 141,423 actions and 46,779 trades logged. Aggregate
summary table produced. Cross-reward results identical (as expected
without training), confirming the harness does not leak reward signal
into evaluation.

### Why this matters
Yesterday we 'compared' reward functions by changing them and retraining
once. That gave us noise indistinguishable from results. The new harness
lets us run any (reward, seed, fold) combination through identical
infrastructure with full audit trail, then compare with the Phase 5.5
statistical machinery.

### What we have NOT yet done
- No PPO training has been wired into runner.train_fn yet.
- No reward function has been compared with real training.
- The 'winner' is still undetermined.

### Phase 5.6.2 plan
1. Implement train_fn that runs PPO for N timesteps with given reward.
2. Decide on (timesteps, n_seeds, n_folds) - cost vs statistical power.
3. Execute experiment (likely overnight given expected wallclock).
4. Apply Phase 5.5 statistics module to declare a winner, or admit
   none of the candidates beat random with statistical significance.


---

## Finding 8: Phase 5.6.2 Main Run Had a Bug in PPO Trainer (2026-05-12)

### What happened
Phase 5.6.2 launched as a 63-cell overnight experiment. It completed all
63 cells in 5.43 hours, but 18 of them errored:
  - differential_sharpe : 9/9 cells errored
  - holding_time_penalty: 9/9 cells errored
The other 5 rewards (45 cells) completed successfully.

### Root cause
In aria/agents/ppo_trainer.py, make_env() tried to reconstruct a fresh
reward instance by passing vars(reward_fn) as kwargs to the class:

    rf = reward_fn.__class__(**{
        k: v for k, v in vars(reward_fn).items() if not k.startswith("_")
    })

This only works if every public attribute name equals a constructor
kwarg name. Two rewards broke this assumption:
  - DifferentialSharpeReward.__init__(eta=...) but it stores
    self.A, self.B, self.initialised  -> A, B, initialised are not valid kwargs.
  - HoldingTimePenaltyReward.__init__(target_bars, penalty_per_extra_bar)
    but it stores self.penalty -> 'penalty' is not a valid kwarg.

Both crashed with TypeError on the very first cell, but the runner
caught the exception per-cell, marked them error, and continued. This
is exactly the behaviour we wanted - the bug did not corrupt the rest
of the experiment.

### Why the smoke test didn't catch this
Phase 5.6.1d tested reward functions in isolation and Phase 5.6.1
tested the runner in dry-run mode (RandomAgent, no real training).
Neither test path exercised make_env() inside train_ppo_on_fold().
The single-cell 50K-step training smoke test used raw_return only,
which happens to have no state to misrepresent.

### Fix
Removed the broken reconstruction. The runner already passes a freshly
built reward instance per cell, so calling reward_fn.reset() is both
necessary and sufficient. New make_env():

    def make_env():
        reward_fn.reset()
        env = ARIATradingEnv(train_features, train_labels,
                             logger=None, reward_fn=reward_fn)
        return env

Verified by a fresh 50K-step run of both previously-failing rewards.

### Lesson
Test the full path, not just the components. Future smoke tests must
cover every reward function (or every variant of a key component) so
this class of bug is caught before it costs hours of compute.

### Recovery
Per ARIA_PHASE5_DESIGN.md the experiment is resumable. The 45 OK cells
remain in the DB. Re-running scripts/run_phase562.py will skip the OKs
and re-attempt only the 18 errored cells (estimated ~2 hours).


---

## Finding 9: Phase 5.6.2 Did Not Identify A Skill-Producing Reward (2026-05-13)

### What we measured
After Phase 5.6.2 completed (63 cells, 7 rewards x 3 seeds x 3 folds at
500K timesteps), we applied two layers of analysis:

  1. Unfiltered Phase 5.5 statistical battery
     -> asymmetric_loss came out top with mean Sharpe +0.47 [+0.00, +0.95]

  2. Filtered analysis requiring >= 200 trades per cell (Phase 5 final
     gate behavioural floor)
     -> No reward function produced a single cell with Sharpe CI
        excluding zero AND >= 200 trades AND >= 2 surviving cells

### Why the unfiltered "winner" was a phantom
asymmetric_loss "won" only because 6 of its 9 cells had the agent
making 1 trade or fewer for the entire 23,000-bar test fold. The agent
opened one position at the start of the fold and held to the end. Sharpe
was driven by the directional drift of gold in that year, not by any
trading skill. With the >=200 trade filter applied, only 1 of its 9 cells
survives - not enough to compute a CI.

### Trade-count distribution after Phase 5.6.2 training
  reward                  cells_with_>=200_trades / 9
  asymmetric_loss                      1
  regime_adapted                       0
  risk_adjusted                        3
  differential_sharpe                  4
  holding_time_penalty                 5
  sortino_rolling                      6
  raw_return                           9

The two extremes both fail:
  - asymmetric_loss / regime_adapted / risk_adjusted: teach the agent
    to do nothing (selection bias produces fake positive Sharpes)
  - raw_return / sortino_rolling: teach the agent to overtrade
    (commission costs eat the strategy: filtered Sharpe -2.28 / -2.19)

### Filtered Sharpe (cells with >= 200 trades only)
  reward                  n_cells  mean_sharpe  CI
  differential_sharpe          4   +0.002      [-0.718, +0.721]   <-- best
  holding_time_penalty         5   -0.061      [-1.506, +1.047]
  risk_adjusted                3   -0.184      [-1.275, +0.833]
  sortino_rolling              6   -2.192      [-3.317, -1.318]
  raw_return                   9   -2.284      [-2.835, -1.661]

The only two rewards that produced enough trading activity AND
non-significantly-negative Sharpes are differential_sharpe and
holding_time_penalty. Both are statistically indistinguishable from
zero, but they are the only viable candidates for further investment.

### Implications
1. 500K timesteps is empirically insufficient for any reward in this env.
2. The Phase 5 success gate must include a min-trades floor; "Sharpe CI > 0"
   alone is gameable by trade-suppression.
3. Five of seven reward functions are eliminated from further consideration:
   asymmetric_loss, regime_adapted, risk_adjusted, raw_return, sortino_rolling.
4. Phase 5.6.4 will revalidate differential_sharpe and holding_time_penalty
   at 2M timesteps before any move to Phase 5.7.

### Honest framing
Phase 5.6.2 is not a failure - it is a correctly executed screening
experiment that returned a negative result. The negative result is
itself the most valuable output: we now know what does not work and
why. Per Principle 3 (Failure is Data), this finding is treated as a
project asset.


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
