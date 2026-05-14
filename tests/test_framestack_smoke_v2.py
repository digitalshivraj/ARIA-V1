"""
Phase 5.8.1b v2 - integrated smoke test.

Uses the real train_ppo_on_fold (now n_stack-aware) with config.n_stack=8.
If this trains end-to-end, the runner/trainer/env stack is wired
correctly and we can launch the full 9-cell experiment.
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
from aria.agents.ppo_trainer import train_ppo_on_fold


DB = PROJECT_ROOT / "tests" / "_test_framestack_v2.db"
if DB.exists():
    DB.unlink()

print("Building H1 features...")
features = build_h1_feature_matrix()
hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
X = features[REGIME_FEATURES_H1].values
labels = pd.Series(hmm.predict(X), index=features.index).map(label_map)

config = ExperimentConfig(
    name="framestack_v2_smoke",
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
    notes="Integrated frame-stacking smoke test",
    n_stack=8,
)

runner = ExperimentRunner(
    db_path=DB, config=config, features=features,
    regime_labels=labels, train_fn=train_ppo_on_fold,
)

t = time.time()
exp_id = runner.run()
elapsed = time.time() - t

with sqlite3.connect(str(DB)) as c:
    rows = c.execute(
        "SELECT c.reward_fn, c.status, c.wallclock_s, c.error, "
        "(SELECT COUNT(*) FROM trades t WHERE t.run_id = c.run_id) as n_trades "
        "FROM cells c WHERE c.experiment_id=?",
        (exp_id,)
    ).fetchall()

print(f"\nWallclock: {elapsed:.1f}s")
for r in rows:
    print(f"  reward={r[0]}  status={r[1]}  time={r[2]:.1f}s  trades={r[4]}")
    if r[3]:
        print(f"    error: {r[3].splitlines()[0]}")

assert rows[0][1] == "ok", f"Training failed: {rows[0]}"
assert rows[0][4] > 50, f"Expected meaningful trade count, got {rows[0][4]}"
print("\nFRAME STACKING INTEGRATED SMOKE TEST PASSED")