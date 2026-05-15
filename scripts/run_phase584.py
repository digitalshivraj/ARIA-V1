"""
ARIA V1 - Phase 5.8.4 LSTM Architecture Test (Smoke Gate)

Tests if RecurrentPPO (LSTM policy) reduces the seed-variance
catastrophic basins observed in Phase 5.8.3 (MLP[256,256,256]).

Configuration:
  policy:    MlpLstmPolicy via sb3_contrib.RecurrentPPO
  lstm:      256 hidden units, 1 layer, separate critic LSTM
  mlp head:  [256, 256] post-LSTM
  reward:    differential_sharpe_pressure_mae (same as 5.8.3)
  features:  H1 + cross-asset + session + time (32)
  n_stack:   1 (LSTM provides temporal memory natively)
  budget:    500K timesteps x 2 seeds x 3 folds = 6 cells

Decision criteria for proceeding to 5x5 scaling:
  - >= 5/6 cells trading meaningfully (>=200 trades)
  - No cell below -3.0 Sharpe
  - At least 4/6 cells positive
  - Mean Sharpe > 0

Expected wallclock: ~5 hours.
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
from aria.agents.ppo_trainer import train_recurrent_ppo_on_fold


EXPERIMENT_ID = "phase5_8_4_lstm_smoke"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_8_4"
DB_PATH = RESULTS_DIR / "phase584.db"
LOG_PATH = RESULTS_DIR / "phase584.log"

REWARD_FNS = ["differential_sharpe_pressure_mae"]
N_SEEDS = 2
N_FOLDS = 3
TIMESTEPS = 500_000
NET_ARCH = [256, 256]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("phase584")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.8.4 - LSTM Architecture Smoke Gate")
    log.info("=" * 80)
    log.info(f"Experiment ID: {EXPERIMENT_ID}")
    log.info(f"Reward:        {REWARD_FNS[0]}")
    log.info(f"Architecture:  RecurrentPPO MlpLstmPolicy")
    log.info(f"LSTM:          256 hidden, 1 layer, separate critic")
    log.info(f"MLP head:      {NET_ARCH}")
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
        name="phase5.8.4_lstm_smoke",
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
        notes="Phase 5.8.4: LSTM smoke gate, 2 seeds x 3 folds",
        experiment_id=EXPERIMENT_ID,
        n_stack=1,
        net_arch=NET_ARCH,
    )

    runner = ExperimentRunner(
        db_path=DB_PATH, config=config, features=features,
        regime_labels=labels, train_fn=train_recurrent_ppo_on_fold,
    )

    t_start = time.time()
    log.info("\nStarting LSTM smoke gate. Resumable.")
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
    log.info("\nNext: scripts/analyze_phase584.py for smoke gate verdict.")
    log.info("DONE.")


if __name__ == "__main__":
    main()