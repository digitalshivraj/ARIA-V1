"""
Smoke test for ExperimentRunner with REAL PPO training.

Single cell: 1 reward x 1 seed x 1 fold x 50K timesteps.
Goal: confirm the runner's train_fn wiring works end-to-end before
launching the full 63-cell overnight experiment.

Per Principle 2 (Reproducibility): if this passes, the only remaining
question for the full run is wallclock - not correctness.
"""
import sys
import sqlite3
import time
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import pandas as pd
import joblib

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.regime.hmm_classifier import REGIME_FEATURES
from aria.experiments.runner import (
    ExperimentRunner, ExperimentConfig, print_summary
)
from aria.agents.ppo_trainer import train_ppo_on_fold


PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "tests" / "_test_runner_real_smoke.db"

if DB_PATH.exists():
    DB_PATH.unlink()

print("Loading data...")
df_m1 = load_m1_data()
df_m15 = resample_ohlcv(df_m1, "15min")
df_h1  = resample_ohlcv(df_m1, "1h")
df_d1  = resample_ohlcv(df_m1, "1D")
features = build_feature_matrix(df_m15, df_h1, df_d1)

print("Labelling regimes...")
hmm, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
X = features[REGIME_FEATURES].values
states = hmm.predict(X)
labels = pd.Series(states, index=features.index).map(label_map)

# 1 reward x 1 seed x 1 fold x 50K timesteps
config = ExperimentConfig(
    name="phase5.6.2_smoke",
    reward_fns=["raw_return"],
    n_seeds=1,
    walk_forward={
        "initial_train_end": "2018-01-01",
        "test_window_years": 1.0,
        "n_folds": 1,
        "held_out_after": "2024-01-01",
    },
    train_timesteps=50_000,
    dry_run=False,
    notes="Phase 5.6.2 smoke test: verify real PPO training works through the runner.",
)

runner = ExperimentRunner(
    db_path=DB_PATH,
    config=config,
    features=features,
    regime_labels=labels,
    train_fn=train_ppo_on_fold,
)

t0 = time.time()
exp_id = runner.run()
elapsed = time.time() - t0

# Inspect
conn = sqlite3.connect(str(DB_PATH))
cells = conn.execute(
    "SELECT reward_fn, seed, fold_id, status, wallclock_s, run_id, error "
    "FROM cells WHERE experiment_id = ?", (exp_id,)
).fetchall()
n_runs    = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
n_actions = conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
n_trades  = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
conn.close()

print(f"\nTotal wallclock: {elapsed:.1f}s")
print(f"Runs in DB: {n_runs}  Actions: {n_actions:,}  Trades: {n_trades:,}\n")

for c in cells:
    print(f"  reward={c[0]}  seed={c[1]}  fold={c[2]}  "
          f"status={c[3]}  wallclock={c[4]:.1f}s")
    if c[6]:
        print(f"    ERROR: {c[6].splitlines()[0]}")

print("\nSummary table:")
summary = runner.summarise(exp_id)
print_summary(summary)

# Assertions
assert len(cells) == 1, f"Expected 1 cell, got {len(cells)}"
assert cells[0][3] == "ok", f"Cell did not complete OK: {cells[0]}"
assert n_runs == 1, f"Expected 1 run, got {n_runs}"
assert n_actions > 1000, f"Too few actions: {n_actions}"

print(f"\nREAL TRAINING SMOKE TEST PASSED")
print(f"Extrapolation to full experiment: ~{(cells[0][4] / 50000 * 500000 * 63 / 60):.0f} min "
      f"for 63 cells x 500K timesteps")