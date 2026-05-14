"""
ARIA V1 - Phase 5.8.2.5 Asymmetric MAE Penalty Validation

Hypothesis: the Phase 5.8.2 architecture (stack=8, MLP[256,256,256])
produced real signal (54.6% win rate) but suffered a catastrophic
-6.25 Sharpe blowup in s1f1 because no reward signal taught it to
fear drawdowns.

This run uses the SAME architecture but a new reward that adds an
exponential penalty proportional to unrealized loss percentage.

Configuration:
  reward:    differential_sharpe_pressure_mae (new)
  features:  H1 + cross-asset + session + time (32)
  n_stack:   8
  net_arch:  [256, 256, 256]
  budget:    500K timesteps x 3 seeds x 3 folds = 9 cells

Decision gate:
  PASS:    no cell below -3.0 Sharpe AND mean Sharpe > 0 AND >=200 trades
  FAIL:    architecture-only fix - escalate to Phase 5.8.3 (LSTM)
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


EXPERIMENT_ID = "phase5_8_2_5_mae_penalty"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_8_2_5"
DB_PATH = RESULTS_DIR / "phase5825.db"
LOG_PATH = RESULTS_DIR / "phase5825.log"

N_STACK = 8
NET_ARCH = [256, 256, 256]
REWARD_FNS = ["differential_sharpe_pressure_mae"]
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
log = logging.getLogger("phase5825")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.8.2.5 - Asymmetric MAE Penalty Validation")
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
        name="phase5.8.2.5_mae",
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
        notes="Phase 5.8.2.5: MAE penalty + pressure + bigger MLP + stack=8",
        experiment_id=EXPERIMENT_ID,
        n_stack=N_STACK,
        net_arch=NET_ARCH,
    )

    runner = ExperimentRunner(
        db_path=DB_PATH, config=config, features=features,
        regime_labels=labels, train_fn=train_ppo_on_fold,
    )

    t_start = time.time()
    log.info("\nStarting MAE penalty experiment. Resumable.")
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
    log.info("\nNext: scripts/analyze_phase5825.py for verdict.")
    log.info("DONE.")


if __name__ == "__main__":
    main()