"""
Phase 5.8.2 - Add configurable net_arch to ppo_trainer + runner.

Default net_arch=None preserves SB3 default ([64, 64]).
When net_arch=[256, 256, 256], PPO uses a bigger MLP that can actually
exploit the 280-dim stacked observation from Phase 5.8.1.
"""
from pathlib import Path
import ast

# --- 1. ppo_trainer: add net_arch parameter ---
path1 = Path(r"C:\Aurum_Neural_Edge\aria\agents\ppo_trainer.py")
content1 = path1.read_text(encoding="utf-8")

old_sig = '''def train_ppo_on_fold(
    train_features,
    train_labels,
    reward_fn: RewardFunction,
    seed: int,
    timesteps: int,
    verbose: int = 0,
    n_stack: int = 1,
):'''
new_sig = '''def train_ppo_on_fold(
    train_features,
    train_labels,
    reward_fn: RewardFunction,
    seed: int,
    timesteps: int,
    verbose: int = 0,
    n_stack: int = 1,
    net_arch=None,
):'''
if old_sig in content1:
    content1 = content1.replace(old_sig, new_sig)
    print("Patch 1 (trainer signature): applied")
else:
    print("Patch 1: MISS")

# Find the PPO( call and add policy_kwargs
old_ppo = '''    model = PPO(
        "MlpPolicy",
        vec_env,
        seed=seed,
        verbose=verbose,
        **HYPERPARAMS,
    )'''
new_ppo = '''    policy_kwargs = {}
    if net_arch is not None:
        policy_kwargs["net_arch"] = list(net_arch)

    model = PPO(
        "MlpPolicy",
        vec_env,
        seed=seed,
        verbose=verbose,
        policy_kwargs=policy_kwargs if policy_kwargs else None,
        **HYPERPARAMS,
    )'''
if old_ppo in content1:
    content1 = content1.replace(old_ppo, new_ppo)
    print("Patch 2 (PPO call with policy_kwargs): applied")
else:
    print("Patch 2: MISS")

path1.write_text(content1, encoding="utf-8")

try:
    ast.parse(path1.read_text(encoding="utf-8"))
    print("ppo_trainer.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")

# --- 2. ExperimentConfig: add net_arch field ---
path2 = Path(r"C:\Aurum_Neural_Edge\aria\experiments\runner.py")
content2 = path2.read_text(encoding="utf-8")

old_cfg = '    n_stack: int = 1                     # frame stacking (1 = no stacking)'
new_cfg = '''    n_stack: int = 1                     # frame stacking (1 = no stacking)
    net_arch: Optional[list] = None      # PPO MLP hidden layer sizes (None = SB3 default)'''

if old_cfg in content2:
    content2 = content2.replace(old_cfg, new_cfg)
    print("Patch 3 (config field): applied")
else:
    print("Patch 3: MISS")

# --- 3. Runner: pass net_arch to train_fn ---
old_call = '''self.train_fn(train_features, train_labels, reward_fn,
                             seed, self.config.train_timesteps,
                             n_stack=self.config.n_stack)'''
new_call = '''self.train_fn(train_features, train_labels, reward_fn,
                             seed, self.config.train_timesteps,
                             n_stack=self.config.n_stack,
                             net_arch=self.config.net_arch)'''
if old_call in content2:
    content2 = content2.replace(old_call, new_call)
    print("Patch 4 (runner train_fn call): applied")
else:
    print("Patch 4: MISS")

path2.write_text(content2, encoding="utf-8")

try:
    ast.parse(path2.read_text(encoding="utf-8"))
    print("runner.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")