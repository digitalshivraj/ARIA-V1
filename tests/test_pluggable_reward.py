"""
Verify the pluggable reward mechanism end-to-end.

We run the RandomAgent through the env twice on identical synthetic data:
  - Once with default (RawReturnReward + legacy shaping)
  - Once with each of the other 6 reward functions

The key proof: rewards differ across formulations on the same trajectory.
"""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import numpy as np
import pandas as pd
from aria.gym.trading_env import ARIATradingEnv
from aria.agents.baselines import RandomAgent
from aria.agents.rewards import build_reward, list_rewards


# ----------------------------------------------------------------------
# Build a deterministic synthetic dataset so every run sees the same bars
# ----------------------------------------------------------------------
n = 400
rng = np.random.default_rng(0)
prices = 2000.0 + np.cumsum(rng.normal(0, 0.5, n))

feat = pd.DataFrame(np.zeros((n, 20)), columns=[f"f{i}" for i in range(20)])
feat = feat.rename(columns={"f8": "m15_close"})
feat["m15_close"] = prices
feat.index = pd.date_range("2024-01-01", periods=n, freq="15min", name="Datetime")
labels = pd.Series(["TREND"] * n, index=feat.index)


def run_one(reward_name: str) -> dict:
    """Identical agent, identical seed, identical data -> only reward differs."""
    rf = build_reward(reward_name) if reward_name else None
    env = ARIATradingEnv(feat, labels, reward_fn=rf)
    agent = RandomAgent(seed=42)
    obs, _ = env.reset()
    done = False
    rewards = []
    info = None
    while not done:
        a, _ = agent.predict(obs)
        obs, r, done, _, info = env.step(a)
        rewards.append(r)
    rewards = np.array(rewards)
    return {
        "reward_fn": reward_name or "default(raw+shaping)",
        "n_rewards":   int(rewards.size),
        "mean":     float(rewards.mean()),
        "std":      float(rewards.std()),
        "min":      float(rewards.min()),
        "max":      float(rewards.max()),
        "sum":      float(rewards.sum()),
        "trades":   int(info["trade_count"]),
        "balance":  float(info["balance"]),
    }


print("Running RandomAgent through env with every reward function...\n")
results = []

# First: default (no reward_fn argument)
results.append(run_one(""))
# Then each registered reward
for name in list_rewards():
    results.append(run_one(name))

header = f"{'Reward function':<30} {'mean':>10} {'std':>10} {'min':>10} {'max':>10} {'sum':>10} {'trades':>7} {'balance':>10}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['reward_fn']:<30} {r['mean']:>10.5f} {r['std']:>10.5f} "
          f"{r['min']:>10.4f} {r['max']:>10.4f} {r['sum']:>10.4f} "
          f"{r['trades']:>7} {r['balance']:>10.2f}")

# ----------------------------------------------------------------------
# Critical assertions
# ----------------------------------------------------------------------
print("\nAssertions:")

# 1. Trade count is identical across runs (agent is deterministic)
trade_counts = set(r["trades"] for r in results)
assert len(trade_counts) == 1, f"Trade counts differ across rewards: {trade_counts}"
print(f"  trade_count identical across all runs ({trade_counts.pop()})  PASS")

# 2. Balance is identical across runs (env mechanics independent of reward)
balances = set(round(r["balance"], 4) for r in results)
assert len(balances) == 1, f"Balances differ: {balances}"
print(f"  balance identical across all runs (${balances.pop():.2f})  PASS")

# 3. Reward statistics ARE different (proves rewards are pluggable)
means = [r["mean"] for r in results]
assert len(set(round(m, 6) for m in means)) > 1, \
    f"All reward functions produced same mean: {means}"
print(f"  reward means vary across functions  PASS")

# 4. All rewards finite
for r in results:
    assert np.isfinite(r["mean"]) and np.isfinite(r["std"]), \
        f"Non-finite reward stats for {r['reward_fn']}"
print(f"  all rewards finite (no NaN/inf)  PASS")

print("\nPLUGGABLE REWARD MECHANISM VERIFIED")