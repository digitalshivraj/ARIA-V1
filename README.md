\# ARIA V1 — Adaptive Regime Intelligence Architecture



> A reinforcement-learning trading research system for XAUUSD (spot gold).

> \*\*Status: closed on a forensically-verified negative result.\*\* This is intentional and the most important thing about this project.



\---



\## TL;DR



I spent \~9 days building a complete reinforcement-learning research stack to try to find a profitable, statistically validated trading edge in hourly gold. After \~170 trained agents, six experiment phases, and a four-stage forensic audit, the answer was clear:



\*\*No directional edge exists in hourly XAUUSD using OHLCV + the macro features tested that survives realistic transaction costs at any holding horizon from 4 hours to 5 days.\*\*



The edge that exists is real, but it is roughly one-tenth the size of the spread required to capture it. This is documented with bootstrap confidence intervals, walk-forward validation, shuffled-target controls, purity tests, and cost-aware P\&L.



That is the \*trustworthy\* version of the answer. \~95% of retail algorithmic-trading projects never reach a trustworthy negative — they reach a curve-fit positive and lose money live. This one didn't. \*\*That is the deliverable.\*\*



\---



\## Why this repo exists publicly



Most failed quant projects either get deleted or get dressed up. I'm publishing this one as-is because:



1\. The \*\*methodology\*\* — forensic control ladder, walk-forward statistics, decision records, an auditable trail of every architect error — is reusable and worth more than any single backtest.

2\. The negative result is \*\*rigorously established\*\* and tells you exactly which directions in this problem space are dead ends and why.

3\. Showing real research, including its dead ends, is more honest than yet another "I found alpha" README that quietly omits the costs.



If you're building retail quant systems, the failure modes documented here will save you weeks.



\---



\## What was built



\### Data pipeline

\- 7.8M one-minute (M1) bars of XAUUSD spanning 2003–2026 (\~23 years)

\- Resampled to M15, H1, D1 with proper alignment

\- Cross-asset features: US Dollar Index (DXY) and US 10-Year Treasury yield (TNX), with rate-of-change transforms

\- 32-feature H1 master matrix: technicals + D1 context + cross-asset + session indicators + cyclical time encoding

\- HMM regime classifier (TREND / RANGE / VOLATILE) with cleaner regime separation on H1 vs M15



\### Reinforcement-learning stack

\- Custom OpenAI Gym trading environment with realistic spread/commission modelling

\- Pluggable reward functions (10 implemented and tested)

\- PPO (Proximal Policy Optimization) via `stable-baselines3`

\- RecurrentPPO (LSTM) via `sb3-contrib`

\- Frame stacking for short-term memory

\- Configurable network architectures (`\[64,64]` through `\[256,256,256]`)



\### Diagnostic and statistical infrastructure

\- SQLite-backed trade logger (every action, every trade, full audit)

\- 20+ performance metrics (Sharpe, Sortino, Calmar, MAR, drawdown, win rate, expectancy, etc.)

\- Bootstrap confidence intervals on Sharpe (Lo 2002, probabilistic Sharpe, Hansen-style)

\- Minimum-activity filter (`n\_trades >= 200`) to expose phantom winners

\- Walk-forward validation with strict held-out boundary (2024+ never touched)

\- Bonferroni and Benjamini-Hochberg multiple-comparison correction

\- Crash-resilient experiment runner with `INSERT OR REPLACE` checkpointing



\### The forensic control ladder (the most reusable contribution)

\- \*\*Shuffled-target control\*\* — proves train/test contamination absent

\- \*\*Purity test\*\* — strips price-derived features to isolate non-price signal

\- \*\*Cost-aware P\&L\*\* — net per-trade return after realistic friction

\- \*\*Horizon-scaling diagnostic\*\* — distinguishes real macro edge from mean-reversion artifacts



This ladder caught four artifacts in this project, including ones the architect repeatedly re-introduced. Recommended for any retail quant effort.



\---



\## Experiment phases and what each proved



| Phase | What was tested | Verdict |

|---|---|---|

| 5.6 | 7 reward functions, 63 cells | All failed under activity filter (phantom winners) |

| 5.7.5 | Trade-pressure reward | Solved policy collapse; high seed variance remained |

| 5.8.1 | Frame stacking + small MLP | Worse — signal dilution |

| 5.8.2 | Frame stacking + large MLP | Best win-rate (54.6%) but catastrophic blow-up cell |

| 5.8.2.5 | + Asymmetric drawdown penalty | First positive panel mean; didn't survive scaling |

| 5.8.3 | 5×5 statistical gate (25 cells) | Gate failed — CI straddled zero |

| 5.8.4 | LSTM (RecurrentPPO) | Worse than MLP on every metric |

| 5.8.5 | 5× training budget ablation | \*\*Decisive: undertraining ruled out, overfitting confirmed\*\* |

| 6.0 | Supervised forensic ladder | Three artifacts caught by controls (0.74 AUC, 239-row bug, +48bp result — all proven leakage) |

| 6.1 | Pure-macro + cost-aware P\&L | \*\*Decisive: gross +0.24bp, net −2.24bp/trade\*\* |

| 6.2 | Multi-horizon (1d / 3d / 5d) | Same artifact at low turnover; rejected |



\*\*The defining number:\*\* pure-macro directional AUC = 0.50 with a clean shuffled control of 0.50. Net per-trade return after costs: \*\*−2.24 bp\*\*. Zero of five folds net-positive.



\---



\## What was empirically ruled out



So no future effort wastes time re-testing:



\- RL algorithm choice (PPO, LSTM tested; SAC ruled out by argument — changes optimizer, not state information)

\- Reward function design (10 variants)

\- Network architecture (MLP small/large, frame-stacked, recurrent)

\- Training budget (5× more made it worse, not better)

\- Holding horizon (4h, 1d, 3d, 5d)

\- Sample size (signal regressed toward zero as N grew, not toward stability)



The constraint is not the model, the reward, the network, or the timeframe. \*\*It is that retail-accessible, public-data, short-horizon directional prediction in liquid markets is, after costs, approximately a coin flip.\*\* This is a property of efficient markets, not of gold specifically — and is expected to replicate on FX majors and crypto for the same structural reason.



\---



\## What was NOT ruled out (and would be required to reopen the question)



A credible re-test would need \*all\* of:



1\. \*\*Different information\*\* — order-flow / Level-2 / tick data, not transforms of price (ARIA V2 scope)

2\. \*\*Horizon-aware feature lagging\*\* — features fully realized strictly before the forward window opens (not 1-bar lag for 24-bar horizon)

3\. \*\*P\&L (not AUC) as the primary metric from day one\*\* with non-overlapping trades and realistic costs

4\. \*\*The full shuffle + purity + cost gauntlet applied before any result is believed\*\*



This is effectively a new project (ARIA V2), not a V1 patch.



\---



\## Repository layout



```

ARIA-V1/

├── aria/

│   ├── data\_pipeline.py            # M1 → H1/D1 resampling

│   ├── feature\_engine.py           # M15 features

│   ├── feature\_engine\_h1.py        # H1 master feature matrix

│   ├── data\_sources/cross\_asset.py # DXY + US10Y ingestion

│   ├── regime/                     # HMM regime classifier

│   ├── gym/trading\_env.py          # Custom RL trading env

│   ├── agents/

│   │   ├── ppo\_trainer.py          # PPO + RecurrentPPO trainers

│   │   ├── rewards.py              # 10 pluggable reward functions

│   │   └── baselines.py            # Random / B\&H / MA-cross

│   ├── diagnostics/                # Trade logger, performance, statistics

│   └── experiments/runner.py       # Resumable experiment harness

├── docs/

│   ├── ARIA\_PHILOSOPHY.md          # 10 binding principles

│   ├── ARIA\_FAILURE\_LOG.md         # 14 documented findings

│   ├── decisions/                  # DR001–DR007 decision records

│   ├── results/                    # Per-phase result summaries

│   ├── DEVELOPER\_LOG.md            # Master index

│   └── handoff.md                  # Latest session handoff prompt

├── scripts/

│   ├── run\_phase\*.py               # Phase launchers

│   ├── analyze\_phase\*.py           # Per-phase analyzers

│   └── run\_phase60\_\*.py            # Forensic ladder (the reusable bit)

├── tests/                          # Smoke + integration tests

└── README.md                       # this file

```



\---



\## Key documents to read first



If you want to evaluate this project:



1\. \*\*`docs/ARIA\_FAILURE\_LOG.md`\*\* — 14 findings, including every architect error documented openly

2\. \*\*`docs/decisions/DR007\_aria\_v1\_closed.md`\*\* — the final decision and full evidence base

3\. \*\*`docs/decisions/DR006\_predictive\_research\_pivot.md`\*\* — the strategic pivot mid-project and pre-committed verdict logic

4\. \*\*`scripts/run\_phase61\_macro\_purity\_pnl.py`\*\* — the cleanest example of the forensic ladder

5\. \*\*`scripts/run\_phase60\_leakage\_audit.py`\*\* — how to catch a false positive that looks like a discovery



\---



\## Tech stack



\- Python 3.11

\- `stable-baselines3` 2.8 + `sb3-contrib` 2.8 (RecurrentPPO)

\- `lightgbm`, `xgboost`, `scikit-learn` (supervised forensic tests)

\- `pandas`, `numpy`, `scipy`

\- `hmmlearn` (regime classifier)

\- `yfinance` (cross-asset data)

\- SQLite (trade logging + experiment state)



\---



\## Operating principles



Documented in `docs/ARIA\_PHILOSOPHY.md` and enforced throughout:



1\. \*\*Truth Over Comfort\*\* — a trustworthy negative beats a false positive

2\. \*\*Reproducibility\*\* — every run resumable, every decision recorded

3\. \*\*Failure is Data\*\* — every negative result logged with its diagnosis

4\. \*\*Statistical Significance\*\* — confidence intervals, activity filters, multiple-comparison correction

5\. \*\*Realistic Simulation\*\* — spread, commission, walk-forward, held-out 2024+

6\. \*\*Risk First\*\* — drawdown discipline before edge claims

7\. \*\*Earned Trust\*\* — no untested step toward live capital

8\. \*\*Kill Switch\*\* — pre-committed verdict logic, no goalpost-moving

9\. \*\*Race Car, Not Sedan\*\* — smallest informative experiment first

10\. \*\*Honest Performance Goals\*\* — no fantasy targets



\---



\## What I learned



The biggest single lesson, stated for whoever finds this repo:



\*\*The hard part of quantitative trading is not finding patterns. It is proving that a pattern is larger than the cost of trading it, out-of-sample, with a methodology paranoid enough to catch your own mistakes.\*\*



Three times in this project the harness produced a result that looked like a discovery (AUC 0.74, +48bp net P\&L, a "verdict" computed on 239 rows). Each one was an artifact. Each was caught by the controls. If even one had been believed, the project would have produced a false positive instead of a trustworthy negative — and on a live account, it would have lost money.



The forensic ladder is the deliverable. The rest is plumbing.



\---



\## Status



\*\*Closed.\*\* No further H1 directional experiments planned.



The honest forward options, documented in DR007:



\- \*\*ARIA V2\*\* — microstructure / order-flow data (requires Level-2 data feed, \~6 months, \~30% odds)

\- \*\*Stop\*\* — accept the negative result; infrastructure transfers



Decision belongs to the project owner, informed by external review (mentor / trader / developer), not to more experiments.



\---



\## License



MIT. Use any of this — especially the forensic ladder — in your own research. If it saves you from believing one false positive, it has paid for itself.



\---



\## A note to recruiters and collaborators



This project did not produce a profitable trading system. It produced something I think is rarer in retail quant: a system honest enough to tell its owner when it has nothing real to show. If that distinction matters to you, the code, the decision records, and the failure log are the artifacts to look at — not a P\&L number that doesn't exist.



Built solo over \~9 days of intensive work. The architecture, statistical methodology, and forensic discipline are the durable outputs.

