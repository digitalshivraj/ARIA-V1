# ARIA — Adaptive Regime Intelligence Architecture
## Design Document V1

## Overview
ARIA is a regime-adaptive reinforcement learning trading system for XAUUSD.
Three specialized PPO agents, each trained on a specific market regime,
routed by an HMM classifier, gated by ML risk controls, executed via MT5.

## Architecture
M15 bar + Multi-timeframe features
        |
HMM Regime Classifier (TREND / RANGE / VOLATILE)
        |
Regime-specific PPO Agent
        |
Risk Shield (Isolation Forest veto)
        |
Circuit Breaker + Session Guards
        |
MT5 Execution with Stealth Trail

## Folder Structure
aria/agents/    - Three PPO agents (trend, range, volatile)
aria/gym/       - Custom RL trading environment
aria/regime/    - HMM regime classifier
aria/risk/      - Risk shield, circuit breaker, session guards
aria/execution/ - MT5 execution wrapper

## Data
Primary: 5may2003_10may2026XAUUSD-M1.csv (474MB, local only)
Resampled: M15, H1, D1 (generated in pipeline)
Train: 2003-2022
Test: 2023-2024
Forward: 2025-2026

## Key Principles
- Sharpe-based reward, not raw PnL
- Walk-forward validation only
- No live trading without 4 weeks paper trading
- Git commit after every working step
