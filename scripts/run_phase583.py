"""
ARIA V1 - Phase 5.8.3 Statistical Validation Run

Phase 5.8.2.5 showed strong but not gate-passing signal at 3 seeds x 3 folds:
  - Median filtered Sharpe +0.94, 5/6 cells positive
  - Mean filtered Sharpe +0.68, std 1.56
  - CI [-0.55, +1.68] - lower bound straddles zero
  - 6/9 cells trading, 3/9 light traders (27-53 trades)

This run scales the same configuration to the Phase 5 gate requirement
(5 seeds x 5 folds = 25 cells). If the signal is real, the larger
sample should push the CI lower bound above zero.

Same configuration as 5.8.2.5:
  reward:    differential_sharpe_pressure_mae
  features:  H1 + cross-asset + session + time (32)
  n_stack:   8
  net_arch:  [256, 256, 256]
  budget:    500K timesteps x 5 seeds x 5 folds = 25 cells

Decision gate (Phase 5 final criteria):
  - Filtered Sharpe (>=200 trades) CI lower bound > 0
  - >= 16 of 25 cells trading meaningfully
  - >= 3 of 5 folds positive across seeds
  - Worst single cell > -3.0 Sharpe

Expected wallclock: ~5.5 hours.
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


EXPERIMENT_ID = "phase5_8_3_gate_check"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_8_3"
DB_PATH = RESULTS_DIR / "phase583.db"
LOG_PATH = RESULTS_DIR / "phase583.log"

N_STACK = 8
NET_ARCH = [256, 256, 256]
REWARD_FNS = ["differential_sharpe_pressure_mae"]
N_SEEDS = 5
N_FOLDS = 5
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
log = logging.getLogger("phase583")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.8.3 - Statistical Validation Run (Gate Check)")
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
        name="phase5.8.3_gate_check",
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
        notes="Phase 5.8.3: 5 seeds x 5 folds gate check at 5.8.2.5 config",
        experiment_id=EXPERIMENT_ID,
        n_stack=N_STACK,
        net_arch=NET_ARCH,
    )

    runner = ExperimentRunner(
        db_path=DB_PATH, config=config, features=features,
        regime_labels=labels, train_fn=train_ppo_on_fold,
    )

    t_start = time.time()
    log.info("\nStarting gate-check experiment. Resumable.")
    runner.run()
    elapsed = time.time() - t_start
    log.info(f"\nWallclock: {elapsed/60:.1f} min ({elapsed/3600:.2f}h)")

    summary = runner.summarise(EXPERIMENT_ID)
    log.info("\n" + "=" * 100)
    log.info("RAW SUMMARY")
    log.info("=" * 100)
    if not summary.empty:
        log.info("\n" + summary.to_string(index=False))
        csv_path = RESULTS_DIR / "summary.csv"
        summary.to_csv(csv_path, index=False)
    log.info("\nNext: scripts/analyze_phase583.py for final verdict.")
    log.info("DONE.")


if __name__ == "__main__":
    main()