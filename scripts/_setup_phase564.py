"""
Setup for Phase 5.6.4:
  1) Append Finding 9 to ARIA_FAILURE_LOG.md
  2) Write scripts/run_phase564.py launcher
"""
from pathlib import Path

# -- 1) Failure log entry ----------------------------------------------
log_path = Path(r"C:\Aurum_Neural_Edge\docs\ARIA_FAILURE_LOG.md")
content = log_path.read_text(encoding="utf-8")

finding = """

---

## Finding 9: Phase 5.6.2 Did Not Identify A Skill-Producing Reward (2026-05-13)

### What we measured
After Phase 5.6.2 completed (63 cells, 7 rewards x 3 seeds x 3 folds at
500K timesteps), we applied two layers of analysis:

  1. Unfiltered Phase 5.5 statistical battery
     -> asymmetric_loss came out top with mean Sharpe +0.47 [+0.00, +0.95]

  2. Filtered analysis requiring >= 200 trades per cell (Phase 5 final
     gate behavioural floor)
     -> No reward function produced a single cell with Sharpe CI
        excluding zero AND >= 200 trades AND >= 2 surviving cells

### Why the unfiltered "winner" was a phantom
asymmetric_loss "won" only because 6 of its 9 cells had the agent
making 1 trade or fewer for the entire 23,000-bar test fold. The agent
opened one position at the start of the fold and held to the end. Sharpe
was driven by the directional drift of gold in that year, not by any
trading skill. With the >=200 trade filter applied, only 1 of its 9 cells
survives - not enough to compute a CI.

### Trade-count distribution after Phase 5.6.2 training
  reward                  cells_with_>=200_trades / 9
  asymmetric_loss                      1
  regime_adapted                       0
  risk_adjusted                        3
  differential_sharpe                  4
  holding_time_penalty                 5
  sortino_rolling                      6
  raw_return                           9

The two extremes both fail:
  - asymmetric_loss / regime_adapted / risk_adjusted: teach the agent
    to do nothing (selection bias produces fake positive Sharpes)
  - raw_return / sortino_rolling: teach the agent to overtrade
    (commission costs eat the strategy: filtered Sharpe -2.28 / -2.19)

### Filtered Sharpe (cells with >= 200 trades only)
  reward                  n_cells  mean_sharpe  CI
  differential_sharpe          4   +0.002      [-0.718, +0.721]   <-- best
  holding_time_penalty         5   -0.061      [-1.506, +1.047]
  risk_adjusted                3   -0.184      [-1.275, +0.833]
  sortino_rolling              6   -2.192      [-3.317, -1.318]
  raw_return                   9   -2.284      [-2.835, -1.661]

The only two rewards that produced enough trading activity AND
non-significantly-negative Sharpes are differential_sharpe and
holding_time_penalty. Both are statistically indistinguishable from
zero, but they are the only viable candidates for further investment.

### Implications
1. 500K timesteps is empirically insufficient for any reward in this env.
2. The Phase 5 success gate must include a min-trades floor; "Sharpe CI > 0"
   alone is gameable by trade-suppression.
3. Five of seven reward functions are eliminated from further consideration:
   asymmetric_loss, regime_adapted, risk_adjusted, raw_return, sortino_rolling.
4. Phase 5.6.4 will revalidate differential_sharpe and holding_time_penalty
   at 2M timesteps before any move to Phase 5.7.

### Honest framing
Phase 5.6.2 is not a failure - it is a correctly executed screening
experiment that returned a negative result. The negative result is
itself the most valuable output: we now know what does not work and
why. Per Principle 3 (Failure is Data), this finding is treated as a
project asset.
"""

if "## Finding 9:" not in content:
    log_path.write_text(content + finding, encoding="utf-8")
    print("Failure log: Finding 9 added")
else:
    print("Failure log: Finding 9 already present (skipping)")


# -- 2) Phase 5.6.4 launcher -------------------------------------------
launcher = '''"""
ARIA V1 - Phase 5.6.4 Shortlist Validation Run

Configuration:
    2 rewards x 3 seeds x 3 folds x 2,000,000 timesteps = 12 cells
    Estimated wallclock: ~5.5 hours

Rationale (per ARIA_FAILURE_LOG.md Finding 9): the Phase 5.6.2 screening
eliminated 5 of 7 reward candidates. This run revalidates the two
survivors at 4x more training to determine whether either crosses the
Phase 5 gate (Sharpe CI lower bound > 0 with >=200 trades per cell).

Crash-resilient:
    - Stable experiment_id "phase5_6_4_shortlist_run"
    - WAL journal mode on the experiment DB
    - Per-cell commit on success
    - Rerunning this script resumes where it left off

To launch:
    python scripts/run_phase564.py

To resume after crash / reboot:
    python scripts/run_phase564.py    (same command)

To monitor:
    Get-Content results/phase5_6_4/phase564.log -Tail 30 -Wait
"""
import sys
import time
import logging
from pathlib import Path

PROJECT_ROOT = Path(r"C:\\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import joblib

from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.regime.hmm_classifier import REGIME_FEATURES
from aria.experiments.runner import ExperimentRunner, ExperimentConfig
from aria.agents.ppo_trainer import train_ppo_on_fold


EXPERIMENT_ID = "phase5_6_4_shortlist_run"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5_6_4"
DB_PATH = RESULTS_DIR / "phase564.db"
LOG_PATH = RESULTS_DIR / "phase564.log"

# Phase 5.6.2 survivors only
REWARD_FNS = [
    "differential_sharpe",
    "holding_time_penalty",
]
N_SEEDS = 3
N_FOLDS = 3
TIMESTEPS = 2_000_000

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("phase564")


def main():
    log.info("=" * 80)
    log.info("ARIA Phase 5.6.4 - Shortlist Validation Run (2M timesteps)")
    log.info("=" * 80)
    log.info(f"Experiment ID: {EXPERIMENT_ID}")
    log.info(f"DB:            {DB_PATH}")
    log.info(f"Log:           {LOG_PATH}")
    log.info(f"Rewards:       {REWARD_FNS}")
    log.info(f"Seeds:         {N_SEEDS}")
    log.info(f"Folds:         {N_FOLDS}")
    log.info(f"Timesteps:     {TIMESTEPS:,}")
    log.info(f"Total cells:   {len(REWARD_FNS) * N_SEEDS * N_FOLDS}")

    log.info("\\nLoading data...")
    t = time.time()
    df_m1 = load_m1_data()
    df_m15 = resample_ohlcv(df_m1, "15min")
    df_h1  = resample_ohlcv(df_m1, "1h")
    df_d1  = resample_ohlcv(df_m1, "1D")
    features = build_feature_matrix(df_m15, df_h1, df_d1)
    log.info(f"Features: {len(features):,} rows in {time.time()-t:.1f}s")

    log.info("Labelling regimes...")
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm.pkl")
    X = features[REGIME_FEATURES].values
    states = hmm.predict(X)
    labels = pd.Series(states, index=features.index).map(label_map)
    log.info(f"Regimes labelled: {labels.value_counts().to_dict()}")

    config = ExperimentConfig(
        name="phase5.6.4_shortlist",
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
        notes="Phase 5.6.4 shortlist: differential_sharpe + holding_time_penalty at 2M steps",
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
    log.info("\\nStarting experiment. Crash-safe: rerun this script to resume.")
    runner.run()
    elapsed = time.time() - t_start
    log.info(f"\\nWallclock: {elapsed / 60:.1f} minutes ({elapsed / 3600:.2f} hours)")

    summary = runner.summarise(EXPERIMENT_ID)
    log.info("\\n" + "=" * 100)
    log.info("RAW SUMMARY (per-cell averages, no statistical filter)")
    log.info("=" * 100)
    if summary.empty:
        log.info("No cells completed.")
    else:
        log.info("\\n" + summary.to_string(index=False))
        csv_path = RESULTS_DIR / "summary.csv"
        summary.to_csv(csv_path, index=False)
        log.info(f"\\nSummary CSV: {csv_path}")
    log.info("\\nNext step: run scripts/analyze_phase564.py for full statistical verdict.")
    log.info("DONE.")


if __name__ == "__main__":
    main()
'''

launcher_path = Path(r"C:\Aurum_Neural_Edge\scripts\run_phase564.py")
launcher_path.write_text(launcher, encoding="utf-8")
print(f"Launcher: {launcher_path} written")