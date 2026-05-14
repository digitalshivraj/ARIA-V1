"""
Phase 5.8.1b fix: thread n_stack through ExperimentConfig and the runner
so that training env and evaluation env both build with the same stacking.

Backwards compatible: default n_stack=1 (no stacking, existing behavior).
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\experiments\runner.py")
content = path.read_text(encoding="utf-8")

# ---- 1. Add n_stack field to ExperimentConfig ----
old_cfg = '''    experiment_id: Optional[str] = None  # set to resume a specific run'''
new_cfg = '''    experiment_id: Optional[str] = None  # set to resume a specific run
    n_stack: int = 1                     # frame stacking (1 = no stacking)'''
if old_cfg in content:
    content = content.replace(old_cfg, new_cfg)
    print("Patch 1 (config field): applied")
else:
    print("Patch 1: MISS")

# ---- 2. Pass n_stack to the evaluation env construction ----
old_eval = '''                env = ARIATradingEnv(test_features, test_labels,
                                     logger=logger, reward_fn=reward_fn)'''
new_eval = '''                env = ARIATradingEnv(test_features, test_labels,
                                     logger=logger, reward_fn=reward_fn,
                                     n_stack=self.config.n_stack)'''
if old_eval in content:
    content = content.replace(old_eval, new_eval)
    print("Patch 2 (eval env n_stack): applied")
else:
    print("Patch 2: MISS")

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("runner.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")

# ---- 3. Patch ppo_trainer to use config-injected n_stack ----
path2 = Path(r"C:\Aurum_Neural_Edge\aria\agents\ppo_trainer.py")
content2 = path2.read_text(encoding="utf-8")

old_sig = "def train_ppo_on_fold(\n    train_features,\n    train_labels,\n    reward_fn: RewardFunction,\n    seed: int,\n    timesteps: int,\n    verbose: int = 0,\n):"
new_sig = "def train_ppo_on_fold(\n    train_features,\n    train_labels,\n    reward_fn: RewardFunction,\n    seed: int,\n    timesteps: int,\n    verbose: int = 0,\n    n_stack: int = 1,\n):"
if old_sig in content2:
    content2 = content2.replace(old_sig, new_sig)
    print("Patch 3a (trainer signature): applied")
else:
    print("Patch 3a: MISS - sig pattern differs, will need manual inspection")

old_make = '''    def make_env():
        # The runner already passed us a freshly-built reward instance.
        # Just reset its internal state so this env starts clean.
        reward_fn.reset()
        env = ARIATradingEnv(train_features, train_labels,
                             logger=None, reward_fn=reward_fn)
        return env'''
new_make = '''    def make_env():
        # The runner already passed us a freshly-built reward instance.
        # Just reset its internal state so this env starts clean.
        reward_fn.reset()
        env = ARIATradingEnv(train_features, train_labels,
                             logger=None, reward_fn=reward_fn,
                             n_stack=n_stack)
        return env'''
if old_make in content2:
    content2 = content2.replace(old_make, new_make)
    print("Patch 3b (trainer make_env): applied")
else:
    print("Patch 3b: MISS")

path2.write_text(content2, encoding="utf-8")

try:
    ast.parse(path2.read_text(encoding="utf-8"))
    print("ppo_trainer.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")

# ---- 4. Patch runner to pass n_stack into train_fn ----
content = path.read_text(encoding="utf-8")
# Find the train_fn call site
old_call = "return self.train_fn(train_features, train_labels, reward_fn,"
new_call = ""

# Actually a safer approach: search for the line and add n_stack
import re
pattern = re.compile(
    r"(return self\.train_fn\([^)]*?reward_fn,\s*seed=seed,\s*timesteps=self\.config\.train_timesteps[^)]*?)(\))",
    re.DOTALL,
)
m = pattern.search(content)
if m:
    new_block = m.group(1).rstrip(",\n ") + ",\n                                  n_stack=self.config.n_stack)"
    content = content[:m.start()] + new_block + content[m.end():]
    print("Patch 4 (train_fn call passes n_stack): applied")
else:
    # Fallback: show the surrounding text so we can fix manually
    print("Patch 4: MISS - showing train_fn call context for manual review")
    import re as re2
    for match in re2.finditer(r"self\.train_fn\([^)]*\)", content, re2.DOTALL):
        print("---")
        print(match.group(0)[:500])

path.write_text(content, encoding="utf-8")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("runner.py final parse: clean")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")