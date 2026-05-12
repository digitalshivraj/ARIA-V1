import sys
sys.path.insert(0, r'C:\Aurum_Neural_Edge')
import pandas as pd
import numpy as np
from aria.gym.trading_env import ARIATradingEnv

n = 200
feat = pd.DataFrame(np.random.randn(n, 20), columns=[f'f{i}' for i in range(20)])
feat['m15_close'] = 2000 + np.cumsum(np.random.randn(n))
labels = pd.Series(['TREND'] * n)

env = ARIATradingEnv(feat, labels)
obs, _ = env.reset()
print(f'Obs shape: {obs.shape}')
for _ in range(10):
    action = env.action_space.sample()
    obs, reward, done, _, info = env.step(action)
print(f'Smoke test PASSED | Balance: {info["balance"]:.2f}')