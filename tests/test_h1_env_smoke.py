"""
Smoke test: can ARIATradingEnv accept the new H1 feature matrix?

If yes: we can launch Phase 5.7.4 A/B test directly.
If no: we patch the env first.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import joblib

from aria.feature_engine_h1 import build_h1_feature_matrix
from aria.regime.train_hmm_h1 import REGIME_FEATURES_H1
from aria.gym.trading_env import ARIATradingEnv
from aria.agents.baselines import RandomAgent


def main():
    print("Step 1: build H1 feature matrix...")
    features = build_h1_feature_matrix()

    print(f"\nStep 2: load H1 HMM and label regimes...")
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    X = features[REGIME_FEATURES_H1].values
    states = hmm.predict(X)
    labels = pd.Series(states, index=features.index).map(label_map)
    print(f"Regimes: {labels.value_counts().to_dict()}")

    print("\nStep 3: take a 2000-bar slice and instantiate the env...")
    test_slice = features.iloc[-2000:]
    label_slice = labels.iloc[-2000:]

    env = ARIATradingEnv(test_slice, label_slice, logger=None)
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")

    print("\nStep 4: run RandomAgent for the full slice...")
    obs, _ = env.reset()
    print(f"  First obs shape: {obs.shape}")

    agent = RandomAgent(seed=42)
    n_steps = 0
    total_reward = 0
    while True:
        result = agent.predict(obs)
        action = result[0] if isinstance(result, tuple) else result
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        n_steps += 1
        if terminated or truncated:
            break

    print(f"  Steps completed: {n_steps}")
    print(f"  Total reward: {total_reward:+.4f}")
    print(f"  Final balance: {info.get('balance', 'n/a')}")
    print(f"\nH1 ENV SMOKE TEST PASSED")


if __name__ == "__main__":
    main()