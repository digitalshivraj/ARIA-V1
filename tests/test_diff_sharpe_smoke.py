"""
50K-step smoke test for differential_sharpe.
Confirms the ppo_trainer fix works on the previously-failing reward.
"""
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import pandas as pd
import joblib

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.regime.hmm_classifier import REGIME_FEATURES
from aria.experiments.runner import ExperimentRunner, ExperimentConfig
from aria.agents.ppo_trainer import train_ppo_on_fold


PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
DB_PATH = PROJECT_ROOT / "tests" / "_test_diff_sharpe.db"

if DB_PATH.exists():
    DB_PATH.unlink()

print("Loading data...")
df_m1 = load_m1_data()
df_m15 = resample_ohlcv(df_m1, "15min")
df_h1  = resample_ohlcv(df_m1, "1h")
df_d1  = resample_ohlcv(df_m1, "1D")
features = build_feature_matrix(df_m15, df_h1, df_d1)

print("Labelling regimes...")
hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm.pkl")
X = features[REGIME_FEATURES].values
states = hmm.predict(X)
labels = pd.Series(states, index=features.index).map(label_map)

# Test BOTH previously-failing rewards in one quick run
config = ExperimentConfig(
    name="fix_verify",
    reward_fns=["differential_sharpe", "holding_time_penalty"],
    n_seeds=1,
    walk_forward={
        "initial_train_end": "2018-01-01",
        "test_window_years": 1.0,
        "n_folds": 1,
        "held_out_after": "2024-01-01",
    },
    train_timesteps=50_000,
    dry_run=False,
    notes="Verify ppo_trainer fix on previously failing rewards",
)

runner = ExperimentRunner(
    db_path=DB_PATH,
    config=config,
    features=features,
    regime_labels=labels,
    train_fn=train_ppo_on_fold,
)
exp_id = runner.run()

with sqlite3.connect(str(DB_PATH)) as c:
    rows = c.execute(
        "SELECT reward_fn, status, wallclock_s, substr(error,1,200) "
        "FROM cells WHERE experiment_id=?", (exp_id,)
    ).fetchall()

print("\nResults:")
for r in rows:
    print(f"  {r[0]:<25} status={r[1]:<8} wallclock={r[2]:.1f}s")
    if r[3]:
        print(f"    ERROR: {r[3]}")

ok_count = sum(1 for r in rows if r[1] == "ok")
assert ok_count == 2, f"Expected both to succeed, got {ok_count}"
print("\nFIX VERIFIED - both rewards train without error")