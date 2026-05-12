# ARIA — Project Philosophy
## The Principles We Will Not Violate

This document is the constitution of the ARIA project. Every decision must
align with these principles. If a decision violates these principles, the
decision is wrong — not the principles.

---

## Principle 1: Truth Over Comfort
We will report what the data says, not what we want it to say.

- If an agent loses money, we say it lost money.
- If a result is from luck, we say it is from luck.
- If a backtest is overfit, we kill the model.
- We never round up. We never cherry-pick. We never hide bad numbers.

A profitable backtest that we don't fully understand is more dangerous than
an unprofitable one we do understand.

---

## Principle 2: Reproducibility Above All
Every result must be reproducible from Git.

- Every training run is committed before the run.
- Every result is committed with the exact code that produced it.
- Random seeds are fixed and documented.
- "It worked on my machine" is not acceptable.

If we cannot reproduce a result, the result does not exist.

---

## Principle 3: Failure is Data
Every failure is documented in ARIA_FAILURE_LOG.md.

- What we tried.
- Why we thought it would work.
- Why it failed.
- What we learned.

We do not delete failed experiments. We do not hide them. The failure log
will become our most valuable document.

---

## Principle 4: Statistical Significance, Not Single Numbers
A single backtest result means nothing.

- Multi-seed evaluation (minimum 10 random seeds)
- Walk-forward validation (minimum 5 folds)
- Out-of-sample stability testing
- Confidence intervals on every metric

If we cannot report a confidence interval, we cannot report the result.

---

## Principle 5: Realistic Simulation
The simulator must match reality, or the results are fiction.

- Variable spread modeling (gold spreads widen at news)
- Session-based liquidity (Asian thin, London/NY thick)
- Realistic slippage by volatility
- News event handling
- Weekend gap risk
- Commission per side, not per round-trip

If the simulator is wrong, the agent learns to exploit the simulator,
not the market.

---

## Principle 6: Risk First, Returns Second
Capital preservation always beats return maximization.

- Maximum 2% risk per trade
- Maximum 6% daily drawdown circuit breaker
- Maximum 15% total drawdown kill switch
- Position size based on volatility, not conviction
- Correlation limits across positions

The first goal is to not blow up. The second goal is to be profitable.

---

## Principle 7: No Live Trading Without Earned Trust
Paper trading is mandatory. 8 weeks minimum. No exceptions.

- 4 weeks paper trading on demo
- 4 weeks paper trading with verified metrics
- Live deployment requires passing all success criteria
- First 4 weeks live = minimum position size

We will not skip this. We will not negotiate this.

---

## Principle 8: Kill Switch Always Armed
If the system performs worse than backtest by predefined thresholds,
it is killed automatically.

- Live drawdown > 1.5x backtest max DD = halt
- Live Sharpe < 50% of paper Sharpe = halt
- 5 consecutive losing days = halt and review
- Any unexpected behavior = halt and review

A halted system can be restarted. A blown account cannot.

---

## Principle 9: We Are Building a Race Car, Not a Family Sedan
This is a high-performance system. It will have:

- Complexity
- Many moving parts
- Strict maintenance requirements
- Failure modes we must understand

If you want simplicity, you want a different project. This will be hard.

---

## Principle 10: Honest Performance Goals
We are not building "the world's best" trading bot. That bot does not
exist in the retail space. We are building:

- A statistically validated edge (0.5-1.5 Sharpe ratio)
- Honest performance attribution
- Genuine risk management
- A system that puts us in the top 5% of retail quant systems

We are not Renaissance Technologies. We don't pretend to be.

---

## Signed Agreement
By committing this document to Git, both Lead Architect and
Project Owner (Shivraj) agree to these principles as binding.

Date: 2026-05-12
