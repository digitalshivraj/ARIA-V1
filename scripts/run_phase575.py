"""
ARIA V1 - Phase 5.7.5 Trade-Pressure Reward Validation

Re-run the H1 arm with the trade-pressure variant of differential_sharpe.
We already have the control arm (differential_sharpe on H1) in
results/phase5_7_4/phase574_h1.db. This run adds the treatment arm.

Configuration:
  reward:    differential_sharpe_with_pressure (pressure=0.002)
  features:  H1 + cross-asset + session + time encoding (32 features)
  budget:    500K timesteps x 3 seeds x 3 folds = 9 cells (~60 min)

Decision gate: if filtered Sharpe (>=200 trades) CI lower bound > 0
across the 9 cells, the reward fix worked and Phase 5.7 closes
successfully. We then proceed to Phase 5.8 architecture sprint with a
known-good reward baseline.
"""
import sys
import time
import logging
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import joblib

from aria.feature_engine_h1 import build_h1_feature_matrix
from aria.regime.train_hmm_h1 import REGIME_FEATURES_H1
from aria.experiments.runner import ExperimentRunner, ExperimentConfig
from aria.agents.ppo_trainer import train_ppo_on_fold


EXPERIMENT_ID = "phase5_7_5_pressure"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_7_5"
DB_PATH = RESULTS_DIR / "phase575.db"
LOG_PATH = RESULTS_DIR / "phase575.log"

REWARD_FNS = ["differential_sharpe_with_pressure"]
N_SEEDS = 3
N_FOLDS = 3
TIMESTEPS = 500_000

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("phase575")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.7.5 - Trade-Pressure Reward Validation")
    log.info("=" * 80)
    log.info(f"Experiment ID: {EXPERIMENT_ID}")
    log.info(f"DB:            {DB_PATH}")
    log.info(f"Reward:        differential_sharpe_with_pressure (pressure=0.002)")
    log.info(f"Cells:         {len(REWARD_FNS) * N_SEEDS * N_FOLDS}")
    log.info(f"Timesteps:     {TIMESTEPS:,}")

    log.info("\nBuilding H1 feature matrix...")
    t = time.time()
    features = build_h1_feature_matrix()
    log.info(f"Features: {features.shape}  in {time.time()-t:.1f}s")

    log.info("Labelling regimes...")
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    X = features[REGIME_FEATURES_H1].values
    labels = pd.Series(hmm.predict(X), index=features.index).map(label_map)
    log.info(f"Regimes: {labels.value_counts().to_dict()}")

    config = ExperimentConfig(
        name="phase5.7.5_pressure",
        reward_fns=REWARD_FNS,
        n_seeds=N_SEEDS,
        walk_forward={
            "initial_train_end": "2018-01-01",
            "test_window_years": 1.0,
            "n_folds": N_FOLDS,
            "held_out_after": "2024-01-01",
        },
        train_timesteps=TIMESTEPS,
        dry_run=False,
        notes="Phase 5.7.5: differential_sharpe_with_pressure (k=0.002) on H1+features",
        experiment_id=EXPERIMENT_ID,
    )

    runner = ExperimentRunner(
        db_path=DB_PATH,
        config=config,
        features=features,
        regime_labels=labels,
        train_fn=train_ppo_on_fold,
    )

    t_start = time.time()
    log.info("\nStarting trade-pressure validation run. Resumable.")
    runner.run()
    elapsed = time.time() - t_start
    log.info(f"\nWallclock: {elapsed/60:.1f} min")

    summary = runner.summarise(EXPERIMENT_ID)
    log.info("\n" + "=" * 100)
    log.info("RAW SUMMARY")
    log.info("=" * 100)
    if not summary.empty:
        log.info("\n" + summary.to_string(index=False))
        csv_path = RESULTS_DIR / "summary.csv"
        summary.to_csv(csv_path, index=False)
    log.info("\nNext: scripts/analyze_phase575.py for the full statistical verdict.")
    log.info("DONE.")


if __name__ == "__main__":
    main()