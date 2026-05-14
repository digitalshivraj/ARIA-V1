"""
ARIA V1 - Phase 5.7.4 A/B Test

Trains differential_sharpe reward on H1 features (32 features + 3 regime
one-hot = 35 dims) for 500K timesteps x 3 seeds x 3 folds = 9 cells.

The M15 baseline arm already exists in results/phase5_6_2/phase562.db
(differential_sharpe cells from Phase 5.6.2). We do not retrain it.

After this run completes, analyze_phase574.py will compare the two DBs
side by side using the filtered (>=200 trades) Phase 5.5 stat machinery.

Crash-resilient: resumable via stable experiment_id.

Time estimate: ~35 minutes of compute.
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


EXPERIMENT_ID = "phase5_7_4_h1_arm"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_7_4"
DB_PATH = RESULTS_DIR / "phase574_h1.db"
LOG_PATH = RESULTS_DIR / "phase574_h1.log"

# H1 arm of the A/B test: same reward as Phase 5.6.2, new features
REWARD_FNS = ["differential_sharpe"]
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
log = logging.getLogger("phase574")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.7.4 - A/B Test (H1 arm)")
    log.info("=" * 80)
    log.info(f"Experiment ID: {EXPERIMENT_ID}")
    log.info(f"DB:            {DB_PATH}")
    log.info(f"Rewards:       {REWARD_FNS}")
    log.info(f"Cells:         {len(REWARD_FNS) * N_SEEDS * N_FOLDS}")
    log.info(f"Timesteps:     {TIMESTEPS:,}")

    log.info("\nBuilding H1 feature matrix...")
    t = time.time()
    features = build_h1_feature_matrix()
    log.info(f"Features: {features.shape}  in {time.time()-t:.1f}s")

    log.info("Labelling regimes with H1 HMM...")
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    X = features[REGIME_FEATURES_H1].values
    states = hmm.predict(X)
    labels = pd.Series(states, index=features.index).map(label_map)
    log.info(f"Regimes: {labels.value_counts().to_dict()}")

    config = ExperimentConfig(
        name="phase5.7.4_h1",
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
        notes="Phase 5.7.4 H1 arm: differential_sharpe on H1 + cross-asset + session + time features",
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
    log.info("\nStarting H1 training run. Crash-safe: rerun this script to resume.")
    runner.run()
    elapsed = time.time() - t_start
    log.info(f"\nH1 arm wallclock: {elapsed/60:.1f} min")

    summary = runner.summarise(EXPERIMENT_ID)
    log.info("\n" + "=" * 100)
    log.info("H1 ARM RAW SUMMARY")
    log.info("=" * 100)
    if not summary.empty:
        log.info("\n" + summary.to_string(index=False))
        csv_path = RESULTS_DIR / "summary_h1.csv"
        summary.to_csv(csv_path, index=False)
    log.info("\nNext: run scripts/analyze_phase574.py for the head-to-head verdict.")
    log.info("DONE.")


if __name__ == "__main__":
    main()