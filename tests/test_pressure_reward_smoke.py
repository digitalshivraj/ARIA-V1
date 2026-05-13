"""
Fast smoke test for the trade-pressure reward variants.

100K timesteps x 1 seed x 1 fold x 2 rewards (paired comparison):
  - differential_sharpe         (control)
  - differential_sharpe_with_pressure (treatment)

If the bonus mechanism works, the treatment cell will have markedly
more trades than the control cell. We are NOT looking for profitability
here, just behavioural change.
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

DB = PROJECT_ROOT / "tests" / "_test_pressure_smoke.db"
if DB.exists():
    DB.unlink()

print("Building H1 features...")
features = build_h1_feature_matrix()
hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
X = features[REGIME_FEATURES_H1].values
labels = pd.Series(hmm.predict(X), index=features.index).map(label_map)

config = ExperimentConfig(
    name="pressure_smoke",
    reward_fns=["differential_sharpe", "differential_sharpe_with_pressure"],
    n_seeds=1,
    walk_forward={
        "initial_train_end": "2018-01-01",
        "test_window_years": 1.0,
        "n_folds": 1,
        "held_out_after": "2024-01-01",
    },
    train_timesteps=100_000,
    dry_run=False,
    notes="Smoke test: does the pressure bonus flip the policy from freeze to trade?",
)

runner = ExperimentRunner(
    db_path=DB,
    config=config,
    features=features,
    regime_labels=labels,
    train_fn=train_ppo_on_fold,
)

t = time.time()
exp_id = runner.run()
print(f"\nWallclock: {time.time()-t:.1f}s")

with sqlite3.connect(str(DB)) as c:
    rows = c.execute(
        "SELECT c.reward_fn, c.status, c.wallclock_s, "
        "(SELECT COUNT(*) FROM trades t WHERE t.run_id = c.run_id) as n_trades "
        "FROM cells c WHERE c.experiment_id=? ORDER BY c.reward_fn",
        (exp_id,)
    ).fetchall()

print(f"\n{'reward':<42} {'status':>8} {'wallclock':>10} {'n_trades':>10}")
print("-" * 75)
for r in rows:
    print(f"{r[0]:<42} {r[1]:>8} {r[2]:>10.1f}s {r[3]:>10}")

# Verdict
trades_by_reward = {r[0]: r[3] for r in rows}
control = trades_by_reward.get("differential_sharpe", 0)
treatment = trades_by_reward.get("differential_sharpe_with_pressure", 0)

print(f"\nControl trades:   {control}")
print(f"Treatment trades: {treatment}")
if treatment > control * 3 and treatment >= 50:
    print("RESULT: Pressure bonus IS flipping policy from freeze to trade. Scale up.")
elif treatment > control:
    print("RESULT: Some effect but weak. Consider doubling pressure coefficient.")
else:
    print("RESULT: No flip. Coefficient too small OR mechanism broken.")