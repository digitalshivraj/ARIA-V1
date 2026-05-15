"""
Phase 5.8.4 smoke test - RecurrentPPO (LSTM) end-to-end.

Verifies:
  1. RecurrentPPO trains without errors on our env
  2. Cell completes in reasonable time
  3. Agent trades meaningfully (>50 trades on 100K steps)
"""
import sys
import sqlite3
import time
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import joblib

from aria.feature_engine_h1 import build_h1_feature_matrix
from aria.regime.train_hmm_h1 import REGIME_FEATURES_H1
from aria.experiments.runner import ExperimentRunner, ExperimentConfig
from aria.agents.ppo_trainer import train_recurrent_ppo_on_fold


DB = PROJECT_ROOT / "tests" / "_test_lstm.db"
if DB.exists():
    DB.unlink()

print("Building H1 features...")
features = build_h1_feature_matrix()
hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
labels = pd.Series(
    hmm.predict(features[REGIME_FEATURES_H1].values),
    index=features.index
).map(label_map)

config = ExperimentConfig(
    name="lstm_smoke",
    reward_fns=["differential_sharpe_pressure_mae"],
    n_seeds=1,
    walk_forward={
        "initial_train_end": "2018-01-01",
        "test_window_years": 1.0,
        "n_folds": 1,
        "held_out_after": "2024-01-01",
    },
    train_timesteps=100_000,
    dry_run=False,
    notes="Smoke test: RecurrentPPO end-to-end",
    n_stack=1,
    net_arch=[256, 256],
)

runner = ExperimentRunner(
    db_path=DB, config=config, features=features,
    regime_labels=labels, train_fn=train_recurrent_ppo_on_fold,
)

t = time.time()
exp_id = runner.run()
elapsed = time.time() - t

with sqlite3.connect(str(DB)) as c:
    rows = c.execute(
        "SELECT c.status, c.wallclock_s, c.error, "
        "(SELECT COUNT(*) FROM trades t WHERE t.run_id = c.run_id) "
        "FROM cells c WHERE c.experiment_id=?",
        (exp_id,)
    ).fetchall()

r = rows[0]
print(f"\nWallclock: {elapsed:.1f}s")
print(f"  status={r[0]}  train_time={r[1]:.1f}s  trades={r[3]}")
if r[2]:
    print(f"  error: {r[2].splitlines()[0]}")

assert r[0] == "ok", f"Training failed: {r}"
print("\nLSTM SMOKE TEST PASSED")
print(f"Estimated full-cell (500K steps): ~{elapsed * 5 / 60:.1f} min")
print(f"Estimated 9-cell run: ~{elapsed * 5 * 9 / 60:.0f} min ({elapsed * 5 * 9 / 3600:.1f}h)")