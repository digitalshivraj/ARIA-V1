# ARIA — Phase 5 Detailed Design
## RL Agent Development - The Hard Part

This is the core of ARIA. Get this right, everything else follows.
Get this wrong, nothing else matters.

---

## Why Today Failed

We spent 6 hours iterating on training and got nowhere meaningful. Why:

1. No visibility into what agents were actually doing
2. Reward function changes were reactive guesses
3. 500K training steps was 10x too few
4. Single environment, single seed - statistical noise dominated signal
5. No stress testing on historical crises
6. No baseline comparison (random agent, buy-and-hold)
7. No confidence intervals on results

Phase 5 redesign fixes all of this.

---

## Phase 5.5 - Diagnostic Foundation (Days 1-4)

Before any more training. We cannot fix what we cannot see.

### Deliverables:
1. **Trade Logger**
   - SQLite database recording every trade
   - Entry/exit time, price, reason
   - Regime at entry, regime at exit
   - PnL, holding time, MAE/MFE
   - Action taken vs action distribution

2. **Performance Analyzer**
   - Equity curve plot
   - Drawdown plot
   - Action distribution over time
   - Win rate by regime
   - Profit factor by regime
   - Holding time distribution
   - Trade size distribution

3. **Comparison Baselines**
   - Random agent baseline
   - Buy-and-hold baseline
   - Simple MA crossover baseline
   - "Do nothing" baseline

   If our agent doesn't beat ALL FOUR, we have nothing.

4. **Statistical Tests**
   - T-test vs random baseline
   - Bootstrap confidence intervals
   - Sharpe ratio significance test
   - Multiple comparison correction

### Success Criteria for Phase 5.5:
- [ ] All trades logged to database
- [ ] Equity curves rendered as HTML
- [ ] Per-regime stats automated
- [ ] Random baseline beats current agent (proves agent has no edge yet)
- [ ] Statistical tests implemented and runnable

---

## Phase 5.6 - Reward Function Engineering (Days 5-12)

This is where most quant RL projects die. We will not.

### Reward Formulations to Test:
1. **Raw return** (today's approach) - baseline
2. **Differential Sharpe Ratio** - industry standard
3. **Sortino Ratio** - punishes downside only
4. **Risk-adjusted return** - return / volatility
5. **Asymmetric loss** - 2x penalty for losses vs gains
6. **Holding time penalty** - encourages decisive action
7. **Regime-adapted reward** - different reward per regime

### Methodology:
- Train each formulation with identical hyperparameters
- 5 random seeds per formulation
- Walk-forward validation 5 folds
- Compare on test set across all metrics
- Document why winner won

### Success Criteria for Phase 5.6:
- [ ] 7 reward formulations implemented
- [ ] All trained with identical setup
- [ ] Winner documented with full analysis
- [ ] Loser analysis (why each failed)

---

## Phase 5.7 - Realistic Simulation Upgrade (Days 13-16)

The simulator must match reality.

### Upgrades:
1. **Variable Spread Model**
   - Asian session: 0.50 points base
   - London/NY overlap: 0.20 points base
   - News events: 2-5 points spike
   - Weekend gap: 5-10 points

2. **Session-Based Liquidity**
   - Asian: reduced fill probability
   - London: full liquidity
   - NY: full liquidity
   - Overlap: best liquidity
   - Pre/post market: no trades

3. **Realistic Slippage**
   - f(volatility, position size, session)
   - Adverse selection on stop orders
   - Better fills on limit orders

4. **News Event Simulation**
   - NFP, FOMC, CPI dates marked
   - Spread widening modeled
   - No trading window around events (optional)

5. **Gap Handling**
   - Weekend gaps simulated
   - Open of week stop-loss reality

### Success Criteria for Phase 5.7:
- [ ] Spread varies by session
- [ ] Slippage varies by volatility
- [ ] News dates loaded and respected
- [ ] Backtests run on new simulator are stricter than old

---

## Phase 5.8 - Serious Training Infrastructure (Days 17-23)

500K steps was 10x too few. We fix this.

### Upgrades:
1. **Parallel Environments**
   - 8-16 parallel envs (SubprocVecEnv)
   - 10-20x speedup
   - More diverse experience per epoch

2. **LSTM Policy**
   - Time series benefits from recurrence
   - Captures temporal dependencies MLP misses
   - sb3-contrib RecurrentPPO

3. **Curriculum Learning**
   - Start: simple trending market (2015-2019)
   - Then: ranging market (2014-2015)
   - Then: volatile (2020 COVID)
   - Then: full diverse data

4. **Hyperparameter Search**
   - Learning rate: [1e-5, 3e-4]
   - Batch size: [64, 256, 512]
   - n_steps: [1024, 4096]
   - Entropy: [0.001, 0.1]
   - Bayesian optimization over 30 trials

5. **Training Volume**
   - 5M timesteps minimum per agent
   - 5 random seeds
   - Total compute: 25M timesteps per regime
   - 75M timesteps for full system

### Success Criteria for Phase 5.8:
- [ ] Training time per agent < 4 hours
- [ ] Multiple seeds trained
- [ ] Hyperparameters optimized via search
- [ ] Curriculum learning implemented

---

## Phase 5.9 - Stress Testing (Days 24-28)

A model that only works in 2023-2024 is worthless.

### Stress Tests:
1. **2008 Financial Crisis** (gold: $700 -> $1000)
2. **2011 Gold Peak** ($1500 -> $1900 -> $1500)
3. **2013 Gold Crash** ($1700 -> $1200)
4. **2015 Bear Market** ($1300 -> $1050)
5. **2020 COVID Spike** ($1500 -> $2000 in 4 weeks)
6. **2022 Inflation Spike** ($1800 -> $2080)
7. **Random 30-day windows** (1000 windows, bootstrap)

### Success Criteria for Phase 5.9:
- [ ] System tested on all 6 historical events
- [ ] Performance documented per event
- [ ] No single event causes >20% drawdown
- [ ] Sharpe positive on at least 4 of 6
- [ ] Bootstrap confidence interval positive

---

## Phase 5 Final Success Criteria

Before moving to Phase 6:

- [ ] Out-of-sample Sharpe > 0.8 with 95% CI excluding zero
- [ ] Out-of-sample max drawdown < 15%
- [ ] Win rate > 48% per regime
- [ ] Beats random baseline (p < 0.01)
- [ ] Beats buy-and-hold on risk-adjusted basis
- [ ] Survives all 6 historical stress tests
- [ ] Performance stable across 5+ seeds
- [ ] Performance stable across 5+ walk-forward folds

If we cannot hit these criteria, we do not move to Phase 6.
We iterate, or we kill the project.

---

## Estimated Timeline
- Phase 5.5: 4 days
- Phase 5.6: 8 days
- Phase 5.7: 4 days
- Phase 5.8: 7 days
- Phase 5.9: 5 days
- **Total: 28 days = 4 weeks of focused work**

This is the realistic timeline. Anything less is wishful thinking.
