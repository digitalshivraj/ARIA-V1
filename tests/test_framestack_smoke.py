"""
Phase 5.8.1b - Smoke test for frame stacking.

Three layers of testing:
  1. Unit-level: env shape correctness with n_stack=1 and n_stack=8
  2. Behavioural: frame buffer rolls forward in step()
  3. Integration: PPO can train end-to-end with stacked observations
"""
import sys
import sqlite3
import time
from pathlib import Path

import numpy as np
PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import joblib

from aria.feature_engine_h1 import build_h1_feature_matrix
from aria.regime.train_hmm_h1 import REGIME_FEATURES_H1
from aria.gym.trading_env import ARIATradingEnv
from aria.agents.rewards import build_reward
from aria.experiments.runner import ExperimentRunner, ExperimentConfig
from aria.agents.ppo_trainer import train_ppo_on_fold


def test_shapes():
    print("Test 1: observation shape correctness")
    features = build_h1_feature_matrix().iloc[-3000:]
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    X = features[REGIME_FEATURES_H1].values
    labels = pd.Series(hmm.predict(X), index=features.index).map(label_map)

    env1 = ARIATradingEnv(features, labels, n_stack=1)
    obs, _ = env1.reset()
    assert obs.shape == (35,), f"n_stack=1 expected (35,), got {obs.shape}"
    print(f"  n_stack=1: obs shape {obs.shape}  PASS")

    env8 = ARIATradingEnv(features, labels, n_stack=8)
    obs, _ = env8.reset()
    assert obs.shape == (280,), f"n_stack=8 expected (280,), got {obs.shape}"
    print(f"  n_stack=8: obs shape {obs.shape}  PASS")

    # Cold-start: first obs should be 8 copies of the same frame
    first_frame = obs[:35]
    for i in range(1, 8):
        chunk = obs[i*35:(i+1)*35]
        assert np.allclose(chunk, first_frame), \
            f"At cold start, frame {i} should equal frame 0"
    print(f"  Cold start padding: PASS")

    return env8


def test_buffer_rolls(env8):
    print("\nTest 2: frame buffer rolls forward in step()")
    obs, _ = env8.reset()
    cold_frame = obs[:35].copy()

    for _ in range(10):
        obs, _, _, _, _ = env8.step(0)  # HOLD

    last_chunk = obs[-35:]
    first_chunk = obs[:35]
    assert not np.allclose(first_chunk, cold_frame), \
        "Frame buffer didn't roll - first chunk still equals cold start"
    assert not np.allclose(first_chunk, last_chunk), \
        "First and last chunk identical - buffer stagnant?"
    print(f"  After 10 HOLD steps, buffer rolled: PASS")
    print(f"  Last frame mean: {last_chunk.mean():+.4f}  "
          f"First frame mean: {first_chunk.mean():+.4f}")


def test_ppo_training_with_stack():
    print("\nTest 3: PPO trains end-to-end with n_stack=8")

    features = build_h1_feature_matrix()
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    X = features[REGIME_FEATURES_H1].values
    labels = pd.Series(hmm.predict(X), index=features.index).map(label_map)

    # Monkey-patch the trainer to pass n_stack=8 into the env
    import aria.agents.ppo_trainer as trainer
    original_train = trainer.train_ppo_on_fold

    def patched_train(train_features, train_labels, reward_fn, seed, timesteps, verbose=0):
        # Temporarily inject n_stack via a wrapper of ARIATradingEnv
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        from aria.gym.trading_env import ARIATradingEnv
        import random
        random.seed(seed); np.random.seed(seed)
        import torch
        torch.manual_seed(seed)

        def make_env():
            reward_fn.reset()
            return ARIATradingEnv(train_features, train_labels,
                                   logger=None, reward_fn=reward_fn, n_stack=8)
        vec = DummyVecEnv([make_env])
        model = PPO("MlpPolicy", vec, seed=seed, verbose=0, **trainer.HYPERPARAMS)
        model.learn(total_timesteps=int(timesteps), progress_bar=False)
        return model

    trainer.train_ppo_on_fold = patched_train

    DB = PROJECT_ROOT / "tests" / "_test_framestack.db"
    if DB.exists():
        DB.unlink()

    config = ExperimentConfig(
        name="framestack_smoke",
        reward_fns=["differential_sharpe_with_pressure"],
        n_seeds=1,
        walk_forward={
            "initial_train_end": "2018-01-01",
            "test_window_years": 1.0,
            "n_folds": 1,
            "held_out_after": "2024-01-01",
        },
        train_timesteps=100_000,
        dry_run=False,
        notes="Frame stacking smoke test with n_stack=8",
    )

    runner = ExperimentRunner(
        db_path=DB, config=config, features=features,
        regime_labels=labels, train_fn=patched_train,
    )

    t = time.time()
    exp_id = runner.run()
    elapsed = time.time() - t

    with sqlite3.connect(str(DB)) as c:
        rows = c.execute(
            "SELECT c.reward_fn, c.status, c.wallclock_s, "
            "(SELECT COUNT(*) FROM trades t WHERE t.run_id = c.run_id) as n_trades "
            "FROM cells c WHERE c.experiment_id=?",
            (exp_id,)
        ).fetchall()

    print(f"  Wallclock: {elapsed:.1f}s")
    for r in rows:
        print(f"  reward={r[0]} status={r[1]} time={r[2]:.1f}s trades={r[3]}")
        assert r[1] == "ok", f"Training failed: {r}"
    print(f"  PPO training with n_stack=8: PASS")

    # Restore original trainer
    trainer.train_ppo_on_fold = original_train


def main():
    env8 = test_shapes()
    test_buffer_rolls(env8)
    test_ppo_training_with_stack()
    print("\nFRAME STACKING SMOKE TEST PASSED")


if __name__ == "__main__":
    main()