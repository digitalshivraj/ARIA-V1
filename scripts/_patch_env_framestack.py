"""
Phase 5.8.1a - Add frame stacking to ARIATradingEnv.

Backwards compatible: n_stack=1 (default) behaves exactly like before.
When n_stack>1, _get_obs() returns the last n_stack observations
concatenated, giving the MLP a sliding window of temporal context
without recurrence.

Per ARIA_PHILOSOPHY.md Principle 9: smallest possible architecture
change first, before LSTM.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\gym\trading_env.py")
content = path.read_text(encoding="utf-8")

# ---- 1. Add n_stack to __init__ signature ----
old_sig = '''    def __init__(self, features, regime_labels, logger=None,
                 reward_fn: RewardFunction = None,
                 price_col: str = None):'''
new_sig = '''    def __init__(self, features, regime_labels, logger=None,
                 reward_fn: RewardFunction = None,
                 price_col: str = None,
                 n_stack: int = 1):'''
if old_sig in content:
    content = content.replace(old_sig, new_sig)
    print("Patch 1 (signature): applied")
else:
    print("Patch 1: MISS")

# ---- 2. Store n_stack + initialize frame buffer after observation_space ----
old_init_block = '''        n_obs = len(self.features.columns) + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        self.reset()'''
new_init_block = '''        self._single_obs_dim = len(self.features.columns) + 3
        self.n_stack = int(n_stack)
        if self.n_stack < 1:
            raise ValueError(f"n_stack must be >= 1, got {n_stack}")
        n_obs = self._single_obs_dim * self.n_stack
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        # Frame buffer (initialized in reset)
        from collections import deque
        self._frame_buffer = deque(maxlen=self.n_stack)
        self.reset()'''
if old_init_block in content:
    content = content.replace(old_init_block, new_init_block)
    print("Patch 2 (init block): applied")
else:
    print("Patch 2: MISS")

# ---- 3. Rename _get_obs to _get_single_obs (returns single frame, no stacking) ----
# AND add a new _get_obs that returns stacked frames
old_get_obs = '''    def _get_obs(self):
        row = self.features.iloc[self.current_step].values.astype(np.float32)
        regime = self.regime_labels.iloc[self.current_step]
        regime_onehot = np.array([
            1.0 if regime == "TREND" else 0.0,
            1.0 if regime == "RANGE" else 0.0,
            1.0 if regime == "VOLATILE" else 0.0
        ], dtype=np.float32)
        obs = np.concatenate([row, regime_onehot])
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)'''

new_get_obs = '''    def _get_single_obs(self):
        """Return a single observation frame (without stacking)."""
        row = self.features.iloc[self.current_step].values.astype(np.float32)
        regime = self.regime_labels.iloc[self.current_step]
        regime_onehot = np.array([
            1.0 if regime == "TREND" else 0.0,
            1.0 if regime == "RANGE" else 0.0,
            1.0 if regime == "VOLATILE" else 0.0
        ], dtype=np.float32)
        obs = np.concatenate([row, regime_onehot])
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def _get_obs(self):
        """Return the stacked observation (last n_stack single frames)."""
        single = self._get_single_obs()
        self._frame_buffer.append(single)
        # If buffer not yet full (cold start), pad by repeating the latest frame
        while len(self._frame_buffer) < self.n_stack:
            self._frame_buffer.append(single)
        return np.concatenate(list(self._frame_buffer)).astype(np.float32)'''

if old_get_obs in content:
    content = content.replace(old_get_obs, new_get_obs)
    print("Patch 3 (_get_obs): applied")
else:
    print("Patch 3: MISS")

# ---- 4. Reset must clear frame buffer ----
# Find reset() and add buffer clear at the top
old_reset_head = '''    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 50'''
new_reset_head = '''    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Clear frame stack buffer on every reset
        if hasattr(self, "_frame_buffer"):
            self._frame_buffer.clear()
        self.current_step = 50'''
if old_reset_head in content:
    content = content.replace(old_reset_head, new_reset_head)
    print("Patch 4 (reset clears buffer): applied")
else:
    print("Patch 4: MISS")

path.write_text(content, encoding="utf-8")

# Verify
try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("\ntrading_env.py parses cleanly")
except SyntaxError as e:
    print(f"\nSYNTAX ERROR line {e.lineno}: {e.msg}")