"""
Dry-run smoke test for ExperimentRunner.

Runs 3 reward functions x 1 seed x 2 folds = 6 cells with RandomAgent
substituted for training. Proves end-to-end mechanics work before we
burn real training time.

Per Principle 2 (Reproducibility): if the runner works in dry-run,
the only remaining variable in Phase 5.6.2 is whether real training
adds signal on top of the random baseline.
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
from aria.experiments.runner import (
    ExperimentRunner, ExperimentConfig, print_summary
)

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "tests" / "_test_runner_dryrun.db"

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

# ------------------------------------------------------------------
# Scaled-down dry-run config: 3 rewards x 1 seed x 2 folds = 6 cells
# ------------------------------------------------------------------
config = ExperimentConfig(
    name="phase5.6.1_dryrun",
    reward_fns=["raw_return", "differential_sharpe", "risk_adjusted"],
    n_seeds=1,
    walk_forward={
        "initial_train_end": "2018-01-01",
        "test_window_years": 1.0,
        "n_folds": 2,                  # only first 2 folds for the dry run
        "held_out_after": "2024-01-01",
    },
    train_timesteps=0,
    dry_run=True,
    notes="Phase 5.6.1 dry-run: verify runner mechanics with RandomAgent.",
)

runner = ExperimentRunner(
    db_path=DB_PATH,
    config=config,
    features=features,
    regime_labels=labels,
    train_fn=None,
)

exp_id = runner.run()

# ------------------------------------------------------------------
# Inspect DB
# ------------------------------------------------------------------
print("\nInspecting experiment registry...")
conn = sqlite3.connect(str(DB_PATH))
exp_rows = conn.execute(
    "SELECT experiment_id, n_cells_total, n_cells_done FROM experiments"
).fetchall()
cell_rows = conn.execute(
    "SELECT reward_fn, seed, fold_id, status, wallclock_s, run_id "
    "FROM cells WHERE experiment_id = ? ORDER BY reward_fn, fold_id",
    (exp_id,)
).fetchall()
n_actions = conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
n_trades  = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
n_runs    = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
conn.close()

print(f"  experiments: {exp_rows}")
print(f"  runs in DB:  {n_runs}")
print(f"  actions:     {n_actions:,}")
print(f"  trades:      {n_trades:,}")

print(f"\n  Cell results:")
print(f"  {'reward':<22} {'seed':>5} {'fold':>5} {'status':>8} {'sec':>6}")
print(f"  {'-' * 22} {'-' * 5} {'-' * 5} {'-' * 8} {'-' * 6}")
for r in cell_rows:
    print(f"  {r[0]:<22} {r[1]:>5} {r[2]:>5} {r[3]:>8} {r[4]:>6.1f}")

# ------------------------------------------------------------------
# Aggregate summary
# ------------------------------------------------------------------
summary = runner.summarise(exp_id)
print_summary(summary)

# ------------------------------------------------------------------
# Assertions
# ------------------------------------------------------------------
print("\nAssertions:")

n_expected = len(config.reward_fns) * config.n_seeds * 2
all_ok = all(r[3] == "ok" for r in cell_rows)
assert len(cell_rows) == n_expected, \
    f"Expected {n_expected} cells, got {len(cell_rows)}"
print(f"  {n_expected} cells produced  PASS")

assert all_ok, f"Not all cells OK: {[r for r in cell_rows if r[3] != 'ok']}"
print(f"  all cells status=ok  PASS")

assert n_runs == n_expected, f"Expected {n_expected} runs in DB, got {n_runs}"
print(f"  one TradeLogger run per cell ({n_runs})  PASS")

assert n_actions > 0, "No actions logged"
print(f"  actions logged ({n_actions:,})  PASS")

assert not summary.empty, "Summary table is empty"
print(f"  summary table populated ({len(summary)} rows)  PASS")

print("\nDRY RUN COMPLETE - HARNESS VERIFIED")
print(f"DB: {DB_PATH}")