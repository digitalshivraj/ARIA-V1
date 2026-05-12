# ARIA V1 — Project Roadmap

## Phase 1 — Foundation (Week 1) [IN PROGRESS]
- [x] GitHub repo setup
- [x] ARIA folder structure
- [x] ARIA_DESIGN.md + ROADMAP.md
- [ ] requirements.txt
- [ ] Laptop sync setup

## Phase 2 — Data Pipeline (Week 2)
- [ ] Resample M1 to M15, H1, D1
- [ ] Multi-timeframe feature engine
- [ ] Feature validation
- [ ] Save processed data

## Phase 3 — RL Gym Environment (Weeks 3-4)
- [ ] aria/gym/trading_env.py
- [ ] State space design
- [ ] Action space design
- [ ] Reward function (Sharpe-based)
- [ ] Environment unit tests

## Phase 4 — First PPO Agent (Week 5)
- [ ] First end-to-end training run
- [ ] Baseline performance metrics
- [ ] Overfitting checks

## Phase 5 — HMM Regime Classifier (Week 6)
- [ ] Retrain HMM on M15 data
- [ ] 3 regime labels: TREND / RANGE / VOLATILE
- [ ] Regime validation

## Phase 6 — Three Specialized Agents (Weeks 7-8)
- [ ] agent_trend.zip
- [ ] agent_range.zip
- [ ] agent_volatile.zip
- [ ] Walk-forward validation

## Phase 7 — Risk Infrastructure (Week 9)
- [ ] Risk Shield integration
- [ ] Circuit breaker
- [ ] Session guards
- [ ] Kelly fraction sizing

## Phase 8 — MT5 Execution (Week 10)
- [ ] aria/execution/executor.py
- [ ] Paper trading mode

## Phase 9 — Paper Trading (Weeks 11-14)
- [ ] 4 weeks minimum
- [ ] Daily metrics tracking
- [ ] Pass/fail decision gate

## Phase 10 — Live Deployment (Week 15+)
- [ ] ICMarkets live
- [ ] VPS migration
- [ ] Monitoring + alerts
