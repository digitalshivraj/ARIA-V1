# ARIA — Success Criteria
## What "Working" Actually Means

This document defines, in measurable terms, what success looks like
at every phase. No vibes. No "looks good". Just numbers.

If we cannot meet these criteria, we do not advance.
If we cannot meet these criteria after honest effort, we kill the project.

---

## Phase 5.5 - Diagnostic Foundation Success Criteria

| Metric | Target |
|--------|--------|
| Trades logged to database | 100% of trades |
| Equity curve renders | < 5 seconds |
| Per-regime stats automated | Yes |
| Random baseline implemented | Yes |
| Buy-and-hold baseline implemented | Yes |
| Statistical significance tests | Implemented |

**Gate to advance: All 6 items YES.**

---

## Phase 5.6 - Reward Engineering Success Criteria

| Metric | Target |
|--------|--------|
| Reward formulations tested | At least 7 |
| Random seeds per formulation | At least 5 |
| Walk-forward folds | At least 5 |
| Winner documented with reasoning | Yes |
| Failure analysis for losers | Yes |

**Gate to advance: All 5 items YES.**

---

## Phase 5.7 - Realistic Simulation Success Criteria

| Metric | Target |
|--------|--------|
| Variable spread model | Implemented and tested |
| Session liquidity model | Implemented and tested |
| News event handling | Implemented and tested |
| Gap handling | Implemented and tested |
| Backtests run stricter than old | Confirmed |

**Gate to advance: All 5 items YES.**

---

## Phase 5.8 - Serious Training Success Criteria

| Metric | Target |
|--------|--------|
| Parallel environments | At least 8 |
| Training steps per agent | At least 5M |
| Random seeds per agent | At least 5 |
| Hyperparameter search trials | At least 30 |
| LSTM policy implemented | Yes |
| Curriculum learning implemented | Yes |

**Gate to advance: All 6 items YES.**

---

## Phase 5.9 - Stress Testing Success Criteria

| Stress Test | Pass Criterion |
|-------------|----------------|
| 2008 crisis | Max DD < 25% |
| 2011 peak | Max DD < 20% |
| 2013 crash | Max DD < 25% |
| 2015 bear | Max DD < 20% |
| 2020 COVID | Max DD < 25% |
| 2022 inflation | Max DD < 20% |
| Random 30-day bootstrap | 95% CI > 0 |

**Gate to advance: At least 5 of 7 PASS.**

---

## Phase 5 Final Gate - The Real Test

To advance from Phase 5 to Phase 6, ALL of the following must hold:

### Performance Criteria
| Metric | Minimum | Target |
|--------|---------|--------|
| Out-of-sample Sharpe (mean) | > 0.8 | > 1.0 |
| Out-of-sample Sharpe 95% CI lower | > 0.0 | > 0.3 |
| Max Drawdown | < 18% | < 12% |
| Annualized Return | > 6% | > 10% |
| Calmar Ratio | > 0.5 | > 1.0 |
| Win Rate (overall) | > 45% | > 50% |
| Profit Factor | > 1.15 | > 1.4 |

### Statistical Criteria
- Beats random baseline (p < 0.01)
- Beats buy-and-hold on Sharpe
- Performance stable across 5+ seeds (std/mean < 0.5)
- Performance stable across 5+ walk-forward folds

### Behavioral Criteria
- Uses BUY, SELL, and HOLD (no dominant action > 70%)
- Trade count between 200-2000 per year
- Average holding time between 4 hours and 7 days
- No regime-specific catastrophic failure

### Robustness Criteria
- Survives 5 of 6 historical stress tests
- Performance does not degrade > 30% on out-of-sample
- No single trade > 5% of capital

---

## What Happens If We Fail These Criteria

**Option 1:** Iterate within the phase, document the failure,
try a different approach.

**Option 2:** Move down a phase if blocking issue found.

**Option 3:** Kill the project. Document everything we learned.
This is acceptable. Not every research project succeeds.

The criteria are non-negotiable. We do not lower them to make
ourselves feel better. We either hit them or we admit we cannot.

---

## Phase 6+ Criteria (Preview)

Phase 6 (Risk): Risk Shield reduces backtest DD by >30% with <10% return loss.
Phase 7 (Execution): Live execution latency < 100ms, slippage < expected.
Phase 8 (Paper Trading): 8 weeks paper trading hits 80% of backtest performance.
Phase 9 (Live): Survives first 4 weeks live with no kill-switch triggers.

Each phase has its own success criteria document, written before
the phase begins.
