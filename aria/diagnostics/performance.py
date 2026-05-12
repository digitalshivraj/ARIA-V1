"""
ARIA V1 - Performance Analyzer
Reads run data from a TradeLogger SQLite DB and produces honest metrics.

Per ARIA_PHILOSOPHY.md Principle 1 (Truth Over Comfort): every metric here
is computed from raw trade and action records. Nothing is averaged-up,
nothing is hidden, nothing is invented.

Bars per year assumption for Sharpe annualisation:
    XAUUSD trades roughly 23h/day, 5 days/week.
    M15 -> ~92 bars/day -> ~24,000 bars/year.
"""
import math
import sqlite3
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np


BARS_PER_YEAR_M15 = 24000   # conservative, used for annualised metrics
RISK_FREE_RATE = 0.0        # we report excess-Sharpe vs 0; documented assumption


# ----------------------------------------------------------------------
@dataclass
class RunMetrics:
    run_id: str
    agent_name: str
    n_bars: int
    final_balance: float
    total_return_pct: float
    annualised_return_pct: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown_pct: float
    max_drawdown_bars: int
    n_trades: int
    n_wins: int
    n_losses: int
    win_rate_pct: float
    profit_factor: float
    expectancy: float
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float
    avg_holding_bars: float
    pct_hold: float
    pct_buy: float
    pct_sell: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
class PerformanceAnalyzer:
    """
    Reads a single run from a TradeLogger DB and computes RunMetrics.
    Multi-run comparison via compare_runs() classmethod.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"DB not found: {self.db_path}")

    # ------------------------------------------------------------------
    # Low-level data fetch
    # ------------------------------------------------------------------
    def _conn(self):
        return sqlite3.connect(str(self.db_path))

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT run_id, agent_name, started_at, ended_at, "
                "final_balance, total_trades FROM runs ORDER BY started_at"
            ).fetchall()
        return [
            {"run_id": r[0], "agent_name": r[1], "started_at": r[2],
             "ended_at": r[3], "final_balance": r[4], "total_trades": r[5]}
            for r in rows
        ]

    def _fetch_equity(self, run_id: str) -> np.ndarray:
        with self._conn() as c:
            rows = c.execute(
                "SELECT step, equity FROM actions WHERE run_id = ? ORDER BY step",
                (run_id,)
            ).fetchall()
        if not rows:
            return np.array([])
        return np.array([r[1] for r in rows], dtype=float)

    def _fetch_actions(self, run_id: str) -> np.ndarray:
        with self._conn() as c:
            rows = c.execute(
                "SELECT action FROM actions WHERE run_id = ? ORDER BY step",
                (run_id,)
            ).fetchall()
        return np.array([r[0] for r in rows], dtype=int)

    def _fetch_trades(self, run_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            cur = c.execute(
                "SELECT direction, entry_regime, exit_regime, net_pnl, "
                "holding_bars, mae, mfe FROM trades WHERE run_id = ?",
                (run_id,)
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def _fetch_run_meta(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            row = c.execute(
                "SELECT run_id, agent_name, n_bars, final_balance "
                "FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if not row:
            return None
        return {"run_id": row[0], "agent_name": row[1],
                "n_bars": row[2], "final_balance": row[3]}

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _drawdown(equity: np.ndarray):
        """Return max drawdown pct (negative) and its duration in bars."""
        if equity.size == 0:
            return 0.0, 0
        peak = np.maximum.accumulate(equity)
        dd = (equity - peak) / peak
        max_dd = float(dd.min()) * 100.0
        # Duration: longest stretch where equity < peak
        below = dd < 0
        if not below.any():
            return 0.0, 0
        # walk to find longest run of True
        max_run = run = 0
        for x in below:
            if x:
                run += 1
                if run > max_run:
                    max_run = run
            else:
                run = 0
        return max_dd, int(max_run)

    @staticmethod
    def _sharpe(returns: np.ndarray, bars_per_year=BARS_PER_YEAR_M15) -> float:
        if returns.size < 2:
            return 0.0
        mu = float(np.mean(returns))
        sd = float(np.std(returns, ddof=1))
        if sd < 1e-12:
            return 0.0
        return (mu - RISK_FREE_RATE / bars_per_year) / sd * math.sqrt(bars_per_year)

    @staticmethod
    def _sortino(returns: np.ndarray, bars_per_year=BARS_PER_YEAR_M15) -> float:
        if returns.size < 2:
            return 0.0
        mu = float(np.mean(returns))
        downside = returns[returns < 0]
        if downside.size < 2:
            return 0.0
        dd = float(np.std(downside, ddof=1))
        if dd < 1e-12:
            return 0.0
        return mu / dd * math.sqrt(bars_per_year)

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------
    def analyse(self, run_id: str) -> RunMetrics:
        meta = self._fetch_run_meta(run_id)
        if meta is None:
            raise ValueError(f"run_id not found: {run_id}")

        equity = self._fetch_equity(run_id)
        actions = self._fetch_actions(run_id)
        trades = self._fetch_trades(run_id)

        n_bars = int(equity.size)
        if n_bars == 0:
            raise ValueError(f"No action rows for run_id: {run_id}")

        initial = float(equity[0])
        final = float(equity[-1])

        # ---- returns ----
        bar_returns = np.diff(equity) / equity[:-1] if n_bars > 1 else np.array([])
        total_return_pct = (final - initial) / initial * 100.0
        years = n_bars / BARS_PER_YEAR_M15
        if years > 0:
            ann_return_pct = ((final / initial) ** (1.0 / years) - 1.0) * 100.0
        else:
            ann_return_pct = 0.0

        # ---- risk metrics ----
        max_dd_pct, max_dd_bars = self._drawdown(equity)
        sharpe = self._sharpe(bar_returns)
        sortino = self._sortino(bar_returns)
        calmar = ann_return_pct / abs(max_dd_pct) if abs(max_dd_pct) > 1e-9 else 0.0

        # ---- trade stats ----
        pnls = np.array([t["net_pnl"] for t in trades]) if trades else np.array([])
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        n_trades = int(pnls.size)
        n_wins = int(wins.size)
        n_losses = int(losses.size)
        win_rate = (n_wins / n_trades * 100.0) if n_trades > 0 else 0.0
        gross_win = float(wins.sum()) if wins.size else 0.0
        gross_loss = float(losses.sum()) if losses.size else 0.0
        if gross_loss < 0:
            profit_factor = abs(gross_win / gross_loss) if abs(gross_loss) > 1e-9 else 0.0
        else:
            profit_factor = float("inf") if gross_win > 0 else 0.0
        expectancy = float(pnls.mean()) if pnls.size else 0.0
        avg_win = float(wins.mean()) if wins.size else 0.0
        avg_loss = float(losses.mean()) if losses.size else 0.0
        largest_win = float(wins.max()) if wins.size else 0.0
        largest_loss = float(losses.min()) if losses.size else 0.0
        holding = np.array([t["holding_bars"] for t in trades]) if trades else np.array([])
        avg_hold = float(holding.mean()) if holding.size else 0.0

        # ---- action mix ----
        n_act = actions.size
        pct_hold = float((actions == 0).sum()) / n_act * 100.0 if n_act else 0.0
        pct_buy  = float((actions == 1).sum()) / n_act * 100.0 if n_act else 0.0
        pct_sell = float((actions == 2).sum()) / n_act * 100.0 if n_act else 0.0

        return RunMetrics(
            run_id=run_id,
            agent_name=meta["agent_name"],
            n_bars=n_bars,
            final_balance=final,
            total_return_pct=total_return_pct,
            annualised_return_pct=ann_return_pct,
            sharpe=sharpe,
            sortino=sortino,
            calmar=calmar,
            max_drawdown_pct=max_dd_pct,
            max_drawdown_bars=max_dd_bars,
            n_trades=n_trades,
            n_wins=n_wins,
            n_losses=n_losses,
            win_rate_pct=win_rate,
            profit_factor=profit_factor,
            expectancy=expectancy,
            avg_win=avg_win,
            avg_loss=avg_loss,
            largest_win=largest_win,
            largest_loss=largest_loss,
            avg_holding_bars=avg_hold,
            pct_hold=pct_hold,
            pct_buy=pct_buy,
            pct_sell=pct_sell,
        )

    # ------------------------------------------------------------------
    def per_regime_breakdown(self, run_id: str) -> Dict[str, Dict[str, float]]:
        """Trade stats broken down by entry regime."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT entry_regime, net_pnl FROM trades WHERE run_id = ?",
                (run_id,)
            ).fetchall()
        by = {}
        for regime, pnl in rows:
            r = regime or "UNKNOWN"
            by.setdefault(r, []).append(pnl)
        out = {}
        for regime, pnls in by.items():
            arr = np.array(pnls, dtype=float)
            wins = arr[arr > 0]
            losses = arr[arr < 0]
            wr = wins.size / arr.size * 100.0 if arr.size else 0.0
            gross_w = float(wins.sum()) if wins.size else 0.0
            gross_l = float(losses.sum()) if losses.size else 0.0
            pf = abs(gross_w / gross_l) if abs(gross_l) > 1e-9 else (math.inf if gross_w > 0 else 0.0)
            out[regime] = {
                "n_trades":    int(arr.size),
                "win_rate":    wr,
                "avg_pnl":     float(arr.mean()),
                "profit_factor": pf,
                "total_pnl":   float(arr.sum()),
            }
        return out


# ----------------------------------------------------------------------
def print_report(m: RunMetrics, per_regime: Optional[Dict[str, Dict[str, float]]] = None):
    """Pretty-print a RunMetrics object."""
    print(f"\n{'=' * 60}")
    print(f"  Run: {m.run_id}")
    print(f"  Agent: {m.agent_name}")
    print(f"{'=' * 60}")
    print(f"  Bars analysed     : {m.n_bars:,}")
    print(f"  Final balance     : ${m.final_balance:,.2f}")
    print(f"  Total return      : {m.total_return_pct:+.2f}%")
    print(f"  Annualised return : {m.annualised_return_pct:+.2f}%")
    print()
    print(f"  Sharpe            : {m.sharpe:.3f}")
    print(f"  Sortino           : {m.sortino:.3f}")
    print(f"  Calmar            : {m.calmar:.3f}")
    print(f"  Max drawdown      : {m.max_drawdown_pct:.2f}% ({m.max_drawdown_bars} bars)")
    print()
    print(f"  Trades            : {m.n_trades}")
    print(f"  Win rate          : {m.win_rate_pct:.1f}% "
          f"({m.n_wins} wins / {m.n_losses} losses)")
    pf_str = "inf" if math.isinf(m.profit_factor) else f"{m.profit_factor:.2f}"
    print(f"  Profit factor     : {pf_str}")
    print(f"  Expectancy        : ${m.expectancy:.4f}/trade")
    print(f"  Avg win / loss    : ${m.avg_win:.4f} / ${m.avg_loss:.4f}")
    print(f"  Largest win/loss  : ${m.largest_win:.4f} / ${m.largest_loss:.4f}")
    print(f"  Avg holding bars  : {m.avg_holding_bars:.1f}")
    print()
    print(f"  Action mix        : HOLD {m.pct_hold:.1f}%  "
          f"BUY {m.pct_buy:.1f}%  SELL {m.pct_sell:.1f}%")

    if per_regime:
        print(f"\nPer-regime breakdown:")
        print(f"  {'Regime':<10} {'N':>5} {'WinRate':>9} {'AvgPnL':>10} {'PF':>6} {'TotalPnL':>11}")
        for regime, s in sorted(per_regime.items()):
            pf_s = "inf" if math.isinf(s["profit_factor"]) else f"{s['profit_factor']:.2f}"
            print(f"  {regime:<10} {s['n_trades']:>5} {s['win_rate']:>8.1f}% "
                  f"{s['avg_pnl']:>10.4f} {pf_s:>6} {s['total_pnl']:>11.4f}")


def compare_runs(db_path: Path, run_ids: List[str]) -> List[RunMetrics]:
    """Run analyse() on multiple runs and print a comparison table."""
    pa = PerformanceAnalyzer(db_path)
    metrics = [pa.analyse(rid) for rid in run_ids]

    print(f"\n{'=' * 95}")
    print(f"  MULTI-RUN COMPARISON ({len(metrics)} runs)")
    print(f"{'=' * 95}")
    header = (f"{'Run':<24} {'Return %':>10} {'Sharpe':>8} {'Sortino':>9} "
              f"{'MaxDD %':>9} {'Trades':>7} {'WinR %':>8}")
    print(header)
    print("-" * len(header))
    for m in metrics:
        print(f"{m.agent_name[:24]:<24} {m.total_return_pct:>9.2f}% "
              f"{m.sharpe:>8.3f} {m.sortino:>9.3f} "
              f"{m.max_drawdown_pct:>8.2f}% {m.n_trades:>7} {m.win_rate_pct:>7.1f}%")

    return metrics
