"""
ARIA V1 - Phase 5.8.5 Training Budget Ablation

Tests if Phase 5.8.3's seed variance was caused by undertraining (500K
timesteps for ~250K-param network = 5x under recommended ratio).

Configuration (locked, same as 5.8.2.5 baseline):
  reward:    differential_sharpe_pressure_mae
  features:  H1 + cross-asset + session + time (32)
  n_stack:   8
  net_arch:  [256, 256, 256]
  algorithm: PPO (not LSTM - 5.8.4 rejected)
  budget:    2,500,000 timesteps x 1 seed x 3 folds = 3 cells

Hypothesis: if 500K was insufficient, 2.5M should show:
  - Materially better per-cell Sharpe than 5.8.3 same-fold cells
  - Lower cell-to-cell variance within the seed
  - Higher trade count consistency

Decision gate:
  - PASS: clearly better than 5.8.3 (s0, all folds) at 500K
          -> launch 5x5 at 2.5M as proper gate check (~24h)
  - FAIL: same or worse than 500K baseline
          -> SAC experiment justified (Phase 5.8.6)

Expected wallclock: ~3.5 hours (1 cell ~65 min at 5x budget).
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


EXPERIMENT_ID = "phase5_8_5_budget_ablation"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_8_5"
DB_PATH = RESULTS_DIR / "phase585.db"
LOG_PATH = RESULTS_DIR / "phase585.log"

N_STACK = 8
NET_ARCH = [256, 256, 256]
REWARD_FNS = ["differential_sharpe_pressure_mae"]
N_SEEDS = 1
N_FOLDS = 3
TIMESTEPS = 2_500_000

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("phase585")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.8.5 - Training Budget Ablation")
    log.info("=" * 80)
    log.info(f"Experiment ID: {EXPERIMENT_ID}")
    log.info(f"Reward:        {REWARD_FNS[0]}")
    log.info(f"Architecture:  PPO MlpPolicy {NET_ARCH}")
    log.info(f"n_stack:       {N_STACK}")
    log.info(f"Cells:         {len(REWARD_FNS) * N_SEEDS * N_FOLDS}")
    log.info(f"Timesteps:     {TIMESTEPS:,} (5x baseline)")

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
        name="phase5.8.5_budget_ablation",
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
        notes="Phase 5.8.5: 2.5M timesteps to test undertraining hypothesis",
        experiment_id=EXPERIMENT_ID,
        n_stack=N_STACK,
        net_arch=NET_ARCH,
    )

    runner = ExperimentRunner(
        db_path=DB_PATH, config=config, features=features,
        regime_labels=labels, train_fn=train_ppo_on_fold,
    )

    t_start = time.time()
    log.info("\nStarting budget ablation. Resumable. Expected ~3.5h.")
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
    log.info("\nNext: scripts/analyze_phase585.py for budget-ablation verdict.")
    log.info("DONE.")


if __name__ == "__main__":
    main()