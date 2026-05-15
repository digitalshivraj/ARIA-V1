"""
ARIA V1 - Per-cell PPO trainer

Per ARIA_PHASE5_DESIGN.md Phase 5.6.2: train one PPO agent per cell
(reward x seed x fold) using identical hyperparameters across cells.
The only difference between cells is the reward function, the seed,
and the training data slice.

Per ARIA_PHILOSOPHY.md Principle 2 (Reproducibility): same inputs,
same seed -> same trained policy. PPO + numpy + torch seeds all set.

Per Principle 5 (Realistic Simulation): we train on the same env the
agent will later be evaluated on - same spread, slippage, commission.
"""
import random

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO

from aria.gym.trading_env import ARIATradingEnv
from aria.agents.rewards import RewardFunction


# Hyperparameters held constant across the whole Phase 5.6.2 experiment
# so that reward functions are the only variable. Tuned later in Phase 5.8.
HYPERPARAMS = dict(
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
)


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_ppo_on_fold(
    train_features,
    train_labels,
    reward_fn: RewardFunction,
    seed: int,
    timesteps: int,
    verbose: int = 0,
    n_stack: int = 1,
    net_arch=None,
):
    """
    Train one PPO agent for `timesteps` steps on the given fold data
    using the supplied reward function. Returns the trained model so the
    runner can call model.predict() on the test fold.
    """
    _seed_everything(seed)

    def make_env():
        # The runner already passed us a freshly-built reward instance.
        # Just reset its internal state so this env starts clean.
        reward_fn.reset()
        env = ARIATradingEnv(train_features, train_labels,
                             logger=None, reward_fn=reward_fn,
                             n_stack=n_stack)
        return env

    # DummyVecEnv with a single env keeps the API clean and lets us
    # upgrade to SubprocVecEnv later (Phase 5.8) without changing callers.
    vec_env = DummyVecEnv([make_env])

    policy_kwargs = {}
    if net_arch is not None:
        policy_kwargs["net_arch"] = list(net_arch)

    model = PPO(
        "MlpPolicy",
        vec_env,
        seed=seed,
        verbose=verbose,
        policy_kwargs=policy_kwargs if policy_kwargs else None,
        **HYPERPARAMS,
    )
    model.learn(total_timesteps=int(timesteps), progress_bar=False)
    return model


# ----------------------------------------------------------------------
# Recurrent (LSTM) trainer - Phase 5.8.4
# ----------------------------------------------------------------------
# Same interface as train_ppo_on_fold, but uses RecurrentPPO with
# MlpLstmPolicy. LSTM provides temporal memory natively, so n_stack
# is ignored (forced to 1 internally).
#
# Hypothesis: recurrent network reduces seed-variance catastrophic
# basins observed in Phase 5.8.3 (PPO MLP).


def train_recurrent_ppo_on_fold(
    train_features,
    train_labels,
    reward_fn: RewardFunction,
    seed: int,
    timesteps: int,
    verbose: int = 0,
    n_stack: int = 1,           # accepted for API compatibility, NOT applied
    net_arch=None,              # forwarded as post-LSTM MLP head
    lstm_hidden_size: int = 256,
    n_lstm_layers: int = 1,
    enable_critic_lstm: bool = True,
):
    """Train RecurrentPPO (LSTM policy) on a single fold."""
    _seed_everything(seed)

    def make_env():
        reward_fn.reset()
        env = ARIATradingEnv(
            train_features, train_labels,
            logger=None, reward_fn=reward_fn,
            n_stack=1,
        )
        return env

    vec_env = DummyVecEnv([make_env])

    policy_kwargs = dict(
        lstm_hidden_size=lstm_hidden_size,
        n_lstm_layers=n_lstm_layers,
        enable_critic_lstm=enable_critic_lstm,
        shared_lstm=False,
    )
    if net_arch is not None:
        policy_kwargs["net_arch"] = list(net_arch)

    model = RecurrentPPO(
        "MlpLstmPolicy",
        vec_env,
        seed=seed,
        verbose=verbose,
        policy_kwargs=policy_kwargs,
        **HYPERPARAMS,
    )
    model.learn(total_timesteps=int(timesteps), progress_bar=False)
    return model

