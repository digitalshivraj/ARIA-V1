"""
ARIA V1 - Phase 5.8.1 Frame Stacking Experiment

Configuration matches Phase 5.7.5 exactly except n_stack=8:
  reward:    differential_sharpe_with_pressure
  features:  H1 + cross-asset + session + time (32 features)
  n_stack:   8 frames (vs 1 in Phase 5.7.5)
  budget:    500K timesteps x 3 seeds x 3 folds = 9 cells

Hypothesis: temporal context reduces PPO seed variance, leading to:
  - Lower std Sharpe across cells (target: <1.5 vs 5.7.5's 2.04)
  - Mean Sharpe stays positive or improves
  - Filtered CI lower bound moves toward zero or above

Crash-resilient: stable experiment_id, resumable.
Expected wallclock: ~70 minutes.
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


EXPERIMENT_ID = "phase5_8_1_framestack"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_8_1"
DB_PATH = RESULTS_DIR / "phase581.db"
LOG_PATH = RESULTS_DIR / "phase581.log"

N_STACK = 8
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
log = logging.getLogger("phase581")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.8.1 - Frame Stacking Experiment")
    log.info("=" * 80)
    log.info(f"Experiment ID: {EXPERIMENT_ID}")
    log.info(f"DB:            {DB_PATH}")
    log.info(f"Reward:        {REWARD_FNS[0]}")
    log.info(f"n_stack:       {N_STACK}")
    log.info(f"Cells:         {len(REWARD_FNS) * N_SEEDS * N_FOLDS}")
    log.info(f"Timesteps:     {TIMESTEPS:,}")

    log.info("\nBuilding H1 features...")
    t = time.time()
    features = build_h1_feature_matrix()
    log.info(f"Features: {features.shape}  in {time.time()-t:.1f}s")

    log.info("Labelling regimes...")
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    X = features[REGIME_FEATURES_H1].values
    labels = pd.Series(hmm.predict(X), index=features.index).map(label_map)
    log.info(f"Regimes: {labels.value_counts().to_dict()}")

    config = ExperimentConfig(
        name="phase5.8.1_framestack",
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
        notes=f"Phase 5.8.1: frame stacking n_stack={N_STACK} on differential_sharpe_with_pressure",
        experiment_id=EXPERIMENT_ID,
        n_stack=N_STACK,
    )

    runner = ExperimentRunner(
        db_path=DB_PATH, config=config, features=features,
        regime_labels=labels, train_fn=train_ppo_on_fold,
    )

    t_start = time.time()
    log.info("\nStarting frame-stack experiment. Resumable.")
    runner.run()
    elapsed = time.time() - t_start
    log.info(f"\nWallclock: {elapsed/60:.1f} min")

    summary = runner.summarise(EXPERIMENT_ID)
    log.info("\n" + "=" * 100)
    log.info("RAW SUMMARY (n_stack=8)")
    log.info("=" * 100)
    if not summary.empty:
        log.info("\n" + summary.to_string(index=False))
        csv_path = RESULTS_DIR / "summary.csv"
        summary.to_csv(csv_path, index=False)
    log.info("\nNext: scripts/analyze_phase581.py for verdict + comparison vs 5.7.5.")
    log.info("DONE.")


if __name__ == "__main__":
    main()