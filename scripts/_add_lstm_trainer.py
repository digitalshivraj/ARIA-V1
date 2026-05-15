"""
Phase 5.8.4 - Add LSTM trainer function (RecurrentPPO).

Adds train_recurrent_ppo_on_fold() alongside the existing train_ppo_on_fold().
Both trainers coexist. This preserves the working MLP baseline.

LSTM-specific design choices:
  - Policy: MlpLstmPolicy
  - lstm_hidden_size: 256 (matches prior MLP capacity)
  - n_lstm_layers: 1 (single layer to minimize variance)
  - enable_critic_lstm: True (separate value-head LSTM)
  - shared_lstm: False (critic and actor have independent LSTMs)
  - n_stack: ignored - LSTM provides temporal memory natively
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\agents\ppo_trainer.py")
content = path.read_text(encoding="utf-8")

# Patch 1: add RecurrentPPO import
old_import = "from stable_baselines3 import PPO\nfrom stable_baselines3.common.vec_env import DummyVecEnv"
new_import = """from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO"""

if old_import in content:
    content = content.replace(old_import, new_import)
    print("Patch 1: RecurrentPPO import added")
elif "from sb3_contrib import RecurrentPPO" in content:
    print("Patch 1: already present")
else:
    print("Patch 1: MISS")

# Patch 2: append the LSTM trainer at end of file
lstm_trainer = '''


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
'''

if "def train_recurrent_ppo_on_fold(" not in content:
    content = content.rstrip() + lstm_trainer + "\n"
    print("Patch 2: train_recurrent_ppo_on_fold added")
else:
    print("Patch 2: already present")

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("ppo_trainer.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")