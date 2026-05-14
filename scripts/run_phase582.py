"""
ARIA V1 - Phase 5.8.2 Bigger MLP + Frame Stacking

Configuration:
  reward:    differential_sharpe_with_pressure (locked from 5.7.5)
  features:  H1 + cross-asset + session + time (32 features)
  n_stack:   8 frames
  net_arch:  [256, 256, 256] (vs default [64, 64])
  budget:    500K timesteps x 3 seeds x 3 folds = 9 cells

Hypothesis: Phase 5.8.1 failed because the default 64-unit MLP couldn't
exploit the 280-dim stacked observation. A 256x3 network has ~4x more
capacity to model temporal patterns.

If this still doesn't reduce seed variance, the architecture genuinely
needs recurrence (Phase 5.8.3, LSTM via RecurrentPPO).

Crash-resilient, resumable.
Expected wallclock: ~120 minutes.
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


EXPERIMENT_ID = "phase5_8_2_bigger_mlp"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_8_2"
DB_PATH = RESULTS_DIR / "phase582.db"
LOG_PATH = RESULTS_DIR / "phase582.log"

N_STACK = 8
NET_ARCH = [256, 256, 256]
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
log = logging.getLogger("phase582")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.8.2 - Bigger MLP + Frame Stacking")
    log.info("=" * 80)
    log.info(f"Experiment ID: {EXPERIMENT_ID}")
    log.info(f"Reward:        {REWARD_FNS[0]}")
    log.info(f"n_stack:       {N_STACK}")
    log.info(f"net_arch:      {NET_ARCH}")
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
        name="phase5.8.2_bigger_mlp",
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
        notes=f"Phase 5.8.2: net_arch={NET_ARCH}, n_stack={N_STACK}, reward=pressure",
        experiment_id=EXPERIMENT_ID,
        n_stack=N_STACK,
        net_arch=NET_ARCH,
    )

    runner = ExperimentRunner(
        db_path=DB_PATH, config=config, features=features,
        regime_labels=labels, train_fn=train_ppo_on_fold,
    )

    t_start = time.time()
    log.info("\nStarting bigger MLP experiment. Resumable.")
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
    log.info("\nNext: scripts/analyze_phase582.py for verdict + comparison.")
    log.info("DONE.")


if __name__ == "__main__":
    main()