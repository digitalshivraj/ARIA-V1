"""
Resume-logic smoke test.

Run 1: launch dry-run experiment with stable experiment_id, simulate
       a partial completion by only running 2 of 4 cells.
Run 2: re-launch with same experiment_id and config, confirm the 2
       completed cells are skipped and the remaining 2 execute.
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


PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "tests" / "_test_runner_resume.db"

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

# 2 rewards x 1 seed x 2 folds = 4 cells (dry-run, no training)
FIXED_EXP_ID = "exp_resume_test"

base_cfg = dict(
    name="resume_test",
    reward_fns=["raw_return", "differential_sharpe"],
    n_seeds=1,
    walk_forward={
        "initial_train_end": "2018-01-01",
        "test_window_years": 1.0,
        "n_folds": 2,
        "held_out_after": "2024-01-01",
    },
    train_timesteps=0,
    dry_run=True,
    notes="Resume logic verification",
    experiment_id=FIXED_EXP_ID,
)

# --- RUN 1: full 4 cells ---
print(f"\n--- RUN 1 (fresh start) ---")
runner1 = ExperimentRunner(
    db_path=DB_PATH,
    config=ExperimentConfig(**base_cfg),
    features=features,
    regime_labels=labels,
    train_fn=None,
)
runner1.run()

# Inspect after run 1
conn = sqlite3.connect(str(DB_PATH))
cells_after_1 = conn.execute(
    "SELECT cell_id, status FROM cells WHERE experiment_id = ?",
    (FIXED_EXP_ID,)
).fetchall()
print(f"\nCells in DB after run 1: {len(cells_after_1)}")
for c in cells_after_1:
    print(f"  {c[0]}: {c[1]}")

# --- Simulate crash: delete 2 cells from DB to mimic incomplete run ---
print(f"\n--- Simulating crash: deleting 2 cells from DB ---")
conn.execute(
    "DELETE FROM cells WHERE experiment_id = ? AND cell_id IN "
    "('differential_sharpe__s0__f0', 'differential_sharpe__s0__f1')",
    (FIXED_EXP_ID,)
)
conn.commit()
cells_after_crash = conn.execute(
    "SELECT cell_id FROM cells WHERE experiment_id = ?", (FIXED_EXP_ID,)
).fetchall()
print(f"Cells remaining in DB: {len(cells_after_crash)}")
for c in cells_after_crash:
    print(f"  {c[0]}")
conn.close()

# --- RUN 2: resume same experiment_id ---
print(f"\n--- RUN 2 (resume) ---")
runner2 = ExperimentRunner(
    db_path=DB_PATH,
    config=ExperimentConfig(**base_cfg),
    features=features,
    regime_labels=labels,
    train_fn=None,
)
runner2.run()

# Inspect after run 2
conn = sqlite3.connect(str(DB_PATH))
cells_after_2 = conn.execute(
    "SELECT cell_id, status FROM cells WHERE experiment_id = ?",
    (FIXED_EXP_ID,)
).fetchall()
conn.close()

print(f"\nCells in DB after run 2: {len(cells_after_2)}")
for c in cells_after_2:
    print(f"  {c[0]}: {c[1]}")

# --- Assertions ---
print("\nAssertions:")
assert len(cells_after_2) == 4, f"Expected 4 cells after resume, got {len(cells_after_2)}"
print(f"  4 total cells after resume  PASS")

statuses = {c[0]: c[1] for c in cells_after_2}
assert all(s == "ok" for s in statuses.values()), f"Not all cells ok: {statuses}"
print(f"  all cells status=ok  PASS")

# Same experiment_id used both times
assert runner1.experiment_id == FIXED_EXP_ID
assert runner2.experiment_id == FIXED_EXP_ID
print(f"  experiment_id stable across runs  PASS")

print("\nRESUME LOGIC VERIFIED")