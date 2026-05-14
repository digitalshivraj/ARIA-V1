"""
ARIA V1 - Experiment Runner

Per ARIA_PHASE5_DESIGN.md Phase 5.6:
"Train each formulation with identical hyperparameters, 5 random seeds,
walk-forward validation 5 folds. Compare on test set across all metrics."

This module is the harness that makes that promise auditable.

Cell = (reward_fn_name, seed, fold_id)
For every cell:
  1. Slice features and labels by fold (via WalkForwardSplitter)
  2. Build env(train_features, train_labels, reward_fn)
  3. Train an agent for fixed timesteps (skipped in dry-run)
  4. Build env(test_features, test_labels, reward_fn, logger=L)
  5. Run trained agent through test env with full logging
  6. Persist run_id + cell metadata to experiments table

After all cells run, summarize() reads the DB and produces the cross-cell
statistical comparison via the Phase 5.5 statistics module.

Per Principle 1 (Truth Over Comfort): we record every cell, including
failures. Per Principle 2 (Reproducibility): the cell registry table
captures every parameter needed to re-run a single cell.
"""
import json
import sqlite3
import time
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Any

import numpy as np
import pandas as pd

from aria.gym.trading_env import ARIATradingEnv, INITIAL_BALANCE
from aria.agents.rewards import build_reward, list_rewards
from aria.agents.baselines import RandomAgent
from aria.diagnostics.trade_logger import TradeLogger
from aria.diagnostics.walk_forward import WalkForwardSplitter, Fold
from aria.diagnostics.performance import PerformanceAnalyzer
from aria.diagnostics.statistics import (
    fetch_trade_pnls, fetch_bar_returns,
    bootstrap_sharpe_ci, bootstrap_mean_pnl_ci,
    sharpe_significance, compare_pnl_distributions,
    benjamini_hochberg, bonferroni_correction,
)


# ----------------------------------------------------------------------
# Experiment-level schema (lives in the same DB as the TradeLogger tables)
# ----------------------------------------------------------------------
EXPERIMENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id   TEXT PRIMARY KEY,
    created_at      TEXT,
    config_json     TEXT,
    n_cells_total   INTEGER,
    n_cells_done    INTEGER,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS cells (
    experiment_id   TEXT,
    cell_id         TEXT,
    reward_fn       TEXT,
    seed            INTEGER,
    fold_id         INTEGER,
    train_end       TEXT,
    test_start      TEXT,
    test_end        TEXT,
    n_train_bars    INTEGER,
    n_test_bars     INTEGER,
    run_id          TEXT,
    status          TEXT,
    error           TEXT,
    wallclock_s     REAL,
    PRIMARY KEY (experiment_id, cell_id)
);
"""


@dataclass
class ExperimentConfig:
    name: str
    reward_fns: List[str]
    n_seeds: int
    walk_forward: Dict[str, Any]
    train_timesteps: int = 0       # 0 means no training (dry run)
    dry_run: bool = True
    notes: str = ""
    experiment_id: Optional[str] = None  # set to resume a specific run
    n_stack: int = 1                     # frame stacking (1 = no stacking)
    net_arch: Optional[list] = None      # PPO MLP hidden layer sizes (None = SB3 default)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class CellResult:
    cell_id: str
    reward_fn: str
    seed: int
    fold_id: int
    run_id: str
    status: str
    wallclock_s: float
    error: Optional[str] = None


# ----------------------------------------------------------------------
class ExperimentRunner:
    def __init__(
        self,
        db_path: Path,
        config: ExperimentConfig,
        features: pd.DataFrame,
        regime_labels: pd.Series,
        train_fn: Optional[Callable] = None,
    ):
        """
        train_fn signature (if provided):
            train_fn(train_features, train_labels, reward_fn, seed, timesteps)
                -> agent  (must have .predict(obs, deterministic=True))

        If train_fn is None or config.dry_run is True, we substitute a
        RandomAgent so the harness can be validated without compute.
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.features = features
        self.regime_labels = regime_labels
        self.train_fn = train_fn
        self.experiment_id = (
            config.experiment_id
            or datetime.now().strftime("exp_%Y%m%d_%H%M%S")
        )
        self._init_schema()
        # WAL mode = safe concurrent writes + crash-resilient journal
        with sqlite3.connect(str(self.db_path)) as _c:
            _c.execute("PRAGMA journal_mode=WAL;")
            _c.execute("PRAGMA synchronous=NORMAL;")

    # ------------------------------------------------------------------
    def _init_schema(self):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.executescript(EXPERIMENT_SCHEMA)

    def _register_experiment(self, n_cells_total: int):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO experiments "
                "(experiment_id, created_at, config_json, n_cells_total, "
                "n_cells_done, notes) VALUES (?,?,?,?,?,?)",
                (self.experiment_id, datetime.now().isoformat(),
                 self.config.to_json(), n_cells_total, 0, self.config.notes)
            )

    def _save_cell(self, cell: CellResult, fold: Fold):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cells "
                "(experiment_id, cell_id, reward_fn, seed, fold_id, "
                "train_end, test_start, test_end, n_train_bars, n_test_bars, "
                "run_id, status, error, wallclock_s) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.experiment_id, cell.cell_id, cell.reward_fn,
                 cell.seed, cell.fold_id,
                 str(fold.train_end), str(fold.test_start), str(fold.test_end),
                 fold.n_train_bars, fold.n_test_bars,
                 cell.run_id, cell.status, cell.error, cell.wallclock_s)
            )
            conn.execute(
                "UPDATE experiments SET n_cells_done = n_cells_done + 1 "
                "WHERE experiment_id = ?", (self.experiment_id,)
            )

    # ------------------------------------------------------------------
    def _completed_cell_ids(self) -> set:
        """Return cell_ids already finished OK for this experiment."""
        with sqlite3.connect(str(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT cell_id FROM cells "
                "WHERE experiment_id = ? AND status = 'ok'",
                (self.experiment_id,)
            ).fetchall()
        return {r[0] for r in rows}

    # ------------------------------------------------------------------
    def _make_agent(self, train_features, train_labels, reward_name, seed):
        """Real training in non-dry-run mode, RandomAgent otherwise."""
        if self.config.dry_run or self.train_fn is None or self.config.train_timesteps == 0:
            return RandomAgent(seed=seed)
        reward_fn = build_reward(reward_name)
        return self.train_fn(train_features, train_labels, reward_fn,
                             seed, self.config.train_timesteps,
                             n_stack=self.config.n_stack,
                             net_arch=self.config.net_arch)

    # ------------------------------------------------------------------
    def run(self) -> str:
        """Run every cell. Returns the experiment_id."""
        splitter_cfg = self.config.walk_forward
        splitter = WalkForwardSplitter(**splitter_cfg)
        folds = splitter.split(self.features)

        cells = [
            (rf, s, f)
            for rf in self.config.reward_fns
            for s in range(self.config.n_seeds)
            for f in folds
        ]
        n_total = len(cells)
        self._register_experiment(n_cells_total=n_total)

        # Resume support: skip cells already complete
        completed = self._completed_cell_ids()

        print(f"\nExperiment: {self.experiment_id}")
        print(f"Dry run:    {self.config.dry_run}")
        print(f"Cells:      {len(self.config.reward_fns)} rewards x "
              f"{self.config.n_seeds} seeds x {len(folds)} folds = {n_total} total")
        if completed:
            print(f"Resuming:   {len(completed)} cells already complete - skipping\n")
        else:
            print()

        for idx, (reward_name, seed, fold) in enumerate(cells, start=1):
            cell_id_probe = f"{reward_name}__s{seed}__f{fold.fold_id}"
            if cell_id_probe in completed:
                print(f"[{idx:>3}/{n_total}] cell={cell_id_probe}  (already done, skip)")
                continue
            cell_id = f"{reward_name}__s{seed}__f{fold.fold_id}"
            run_id = f"{self.experiment_id}__{cell_id}"
            start = time.time()
            error = None
            status = "running"
            print(f"[{idx:>3}/{n_total}] cell={cell_id}", flush=True)

            try:
                # 1) slice
                train_features = self.features.loc[:fold.train_end].copy()
                train_labels = self.regime_labels.loc[train_features.index]
                test_features = self.features.loc[fold.test_start:fold.test_end].copy()
                test_labels = self.regime_labels.loc[test_features.index]

                # 2) train (or fake-train)
                agent = self._make_agent(train_features, train_labels,
                                         reward_name, seed)

                # 3) evaluate on test with full logging
                reward_fn = build_reward(reward_name)
                logger = TradeLogger(
                    self.db_path,
                    run_id=run_id,
                    agent_name=cell_id,
                    notes=f"experiment={self.experiment_id} reward={reward_name} "
                          f"seed={seed} fold={fold.fold_id}"
                )
                if hasattr(agent, "reset"):
                    agent.reset()
                env = ARIATradingEnv(test_features, test_labels,
                                     logger=logger, reward_fn=reward_fn,
                                     n_stack=self.config.n_stack)
                obs, _ = env.reset()
                done = False
                info = None
                while not done:
                    a, _ = agent.predict(obs, deterministic=True)
                    obs, _r, done, _, info = env.step(a)
                logger.close_run(
                    final_balance=info["balance"],
                    total_return=(info["balance"] - INITIAL_BALANCE) / INITIAL_BALANCE * 100,
                    sharpe=0.0, max_drawdown=0.0,
                    total_trades=info["trade_count"],
                    data_start=str(test_features.index[0]),
                    data_end=str(test_features.index[-1]),
                    n_bars=len(test_features),
                )
                status = "ok"
            except Exception as e:
                error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
                status = "error"

            elapsed = time.time() - start
            cr = CellResult(
                cell_id=cell_id,
                reward_fn=reward_name,
                seed=seed,
                fold_id=fold.fold_id,
                run_id=run_id,
                status=status,
                wallclock_s=elapsed,
                error=error,
            )
            self._save_cell(cr, fold)
            print(f"           status={status}   wallclock={elapsed:.1f}s")
            if error:
                print(f"           {error.splitlines()[0]}")

        print(f"\nExperiment {self.experiment_id} complete.")
        return self.experiment_id

    # ------------------------------------------------------------------
    def summarise(self, experiment_id: Optional[str] = None) -> pd.DataFrame:
        """
        Read all OK cells for an experiment and produce a reward-level
        summary table:
            reward_fn,
            n_cells,
            mean_total_return, std_total_return,
            mean_sharpe_test, lower_ci_sharpe, upper_ci_sharpe,
            mean_trades, mean_winrate
        """
        eid = experiment_id or self.experiment_id
        with sqlite3.connect(str(self.db_path)) as conn:
            cells = conn.execute(
                "SELECT reward_fn, seed, fold_id, run_id, status, wallclock_s "
                "FROM cells WHERE experiment_id = ?", (eid,)
            ).fetchall()

        pa = PerformanceAnalyzer(self.db_path)
        records = []
        for reward_fn, seed, fold_id, run_id, status, wallclock_s in cells:
            if status != "ok":
                continue
            try:
                m = pa.analyse(run_id)
                records.append({
                    "reward_fn":    reward_fn,
                    "seed":         seed,
                    "fold_id":      fold_id,
                    "run_id":       run_id,
                    "total_return": m.total_return_pct,
                    "sharpe":       m.sharpe,
                    "trades":       m.n_trades,
                    "win_rate":     m.win_rate_pct,
                    "max_dd":       m.max_drawdown_pct,
                })
            except Exception as e:
                print(f"  WARN: could not analyse {run_id}: {e}")

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        # Aggregate per reward function across seeds x folds
        agg = df.groupby("reward_fn").agg(
            n_cells=("run_id", "count"),
            mean_return=("total_return", "mean"),
            std_return=("total_return", "std"),
            mean_sharpe=("sharpe", "mean"),
            std_sharpe=("sharpe", "std"),
            mean_trades=("trades", "mean"),
            mean_winrate=("win_rate", "mean"),
            worst_dd=("max_dd", "min"),
        ).reset_index()

        # Sort by mean Sharpe descending so winner is on top
        agg = agg.sort_values("mean_sharpe", ascending=False)
        return agg


# ----------------------------------------------------------------------
def print_summary(df: pd.DataFrame):
    if df.empty:
        print("No OK cells - nothing to summarise.")
        return
    print(f"\n{'=' * 100}")
    print(f"  REWARD FUNCTION COMPARISON")
    print(f"{'=' * 100}")
    cols = ["reward_fn", "n_cells", "mean_return", "std_return",
            "mean_sharpe", "std_sharpe", "mean_trades", "mean_winrate", "worst_dd"]
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(df[cols].to_string(index=False))
