"""
ARIA V1 - HTML Performance Reports
Reads from TradeLogger DB, produces self-contained HTML reports with
equity curve, drawdown, action heatmap, PnL distribution.

Per ARIA_PHILOSOPHY.md Principle 1: charts must show the truth, not
flatter it. No log-scaling tricks, no hidden axes, no cherry-picked windows.
"""
import io
import sqlite3
import base64
import math
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aria.diagnostics.performance import (
    PerformanceAnalyzer, RunMetrics, BARS_PER_YEAR_M15
)


def _fig_to_b64(fig) -> str:
    """Convert matplotlib figure to base64 PNG embedded in HTML."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _equity_chart(equity: np.ndarray, agent_name: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(equity, linewidth=1.0, color="#1f77b4")
    ax.axhline(equity[0], linestyle="--", color="grey", alpha=0.5, linewidth=0.8)
    ax.set_title(f"Equity Curve - {agent_name}")
    ax.set_xlabel("Bar")
    ax.set_ylabel("Equity ($)")
    ax.grid(True, alpha=0.3)
    return _fig_to_b64(fig)


def _drawdown_chart(equity: np.ndarray, agent_name: str) -> str:
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak * 100.0
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(range(len(dd)), dd, 0, color="#d62728", alpha=0.4)
    ax.plot(dd, color="#d62728", linewidth=0.8)
    ax.set_title(f"Drawdown % - {agent_name}")
    ax.set_xlabel("Bar")
    ax.set_ylabel("Drawdown %")
    ax.grid(True, alpha=0.3)
    return _fig_to_b64(fig)


def _action_heatmap(actions: np.ndarray, regimes: list, agent_name: str) -> str:
    """Heatmap of action by regime - shows whether agent behaves differently per regime."""
    regime_names = ["TREND", "RANGE", "VOLATILE"]
    action_names = ["HOLD", "BUY", "SELL"]
    matrix = np.zeros((3, 3), dtype=int)
    for a, r in zip(actions, regimes):
        if r in regime_names and 0 <= a < 3:
            matrix[regime_names.index(r), a] += 1

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(action_names)
    ax.set_yticks(range(3))
    ax.set_yticklabels(regime_names)
    ax.set_title(f"Actions by Regime - {agent_name}")

    # Annotate cells with counts
    for i in range(3):
        for j in range(3):
            v = matrix[i, j]
            color = "white" if v > matrix.max() / 2 else "black"
            ax.text(j, i, f"{v}", ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _fig_to_b64(fig)


def _pnl_distribution(pnls: np.ndarray, agent_name: str) -> str:
    if pnls.size == 0:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"PnL Distribution - {agent_name}")
        ax.axis("off")
        return _fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(pnls, bins=min(50, max(10, pnls.size // 5)), color="#2ca02c", alpha=0.7, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1.0)
    ax.axvline(float(pnls.mean()), color="red", linestyle="--", linewidth=1.0,
               label=f"mean = {pnls.mean():.3f}")
    ax.set_title(f"Trade PnL Distribution - {agent_name}")
    ax.set_xlabel("Net PnL ($)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return _fig_to_b64(fig)


def _format_metric_row(label: str, value, fmt: str = "") -> str:
    if isinstance(value, float) and math.isinf(value):
        v = "inf"
    elif fmt and isinstance(value, (int, float)):
        v = format(value, fmt)
    else:
        v = str(value)
    return f"<tr><th>{label}</th><td>{v}</td></tr>"


def generate_html_report(db_path: Path, run_id: str, output_path: Optional[Path] = None) -> Path:
    """Build a self-contained HTML report for a single run."""
    pa = PerformanceAnalyzer(db_path)
    metrics = pa.analyse(run_id)
    per_regime = pa.per_regime_breakdown(run_id)

    # Fetch data series for charts
    conn = sqlite3.connect(str(db_path))
    equity_rows = conn.execute(
        "SELECT equity FROM actions WHERE run_id = ? ORDER BY step", (run_id,)
    ).fetchall()
    action_rows = conn.execute(
        "SELECT action, regime FROM actions WHERE run_id = ? ORDER BY step", (run_id,)
    ).fetchall()
    pnl_rows = conn.execute(
        "SELECT net_pnl FROM trades WHERE run_id = ?", (run_id,)
    ).fetchall()
    conn.close()

    equity = np.array([r[0] for r in equity_rows], dtype=float)
    actions = np.array([r[0] for r in action_rows], dtype=int)
    regimes = [r[1] for r in action_rows]
    pnls = np.array([r[0] for r in pnl_rows], dtype=float)

    eq_chart = _equity_chart(equity, metrics.agent_name) if equity.size else ""
    dd_chart = _drawdown_chart(equity, metrics.agent_name) if equity.size else ""
    heatmap = _action_heatmap(actions, regimes, metrics.agent_name) if actions.size else ""
    pnl_hist = _pnl_distribution(pnls, metrics.agent_name)

    # Build per-regime table
    regime_rows = ""
    for regime, s in sorted(per_regime.items()):
        pf_s = "inf" if math.isinf(s["profit_factor"]) else f"{s['profit_factor']:.2f}"
        regime_rows += (
            f"<tr><td>{regime}</td><td>{s['n_trades']}</td>"
            f"<td>{s['win_rate']:.1f}%</td><td>${s['avg_pnl']:.4f}</td>"
            f"<td>{pf_s}</td><td>${s['total_pnl']:.4f}</td></tr>"
        )
    if not regime_rows:
        regime_rows = "<tr><td colspan='6' style='text-align:center'>No closed trades</td></tr>"

    pf_str = "inf" if math.isinf(metrics.profit_factor) else f"{metrics.profit_factor:.3f}"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>ARIA Report - {run_id}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 1100px; margin: 30px auto; padding: 0 20px; color: #222; }}
h1 {{ border-bottom: 2px solid #1f77b4; padding-bottom: 6px; }}
h2 {{ color: #1f77b4; margin-top: 30px; }}
table {{ border-collapse: collapse; margin: 10px 0; width: 100%; }}
th, td {{ padding: 6px 12px; text-align: left; border-bottom: 1px solid #ddd; }}
th {{ background: #f4f6f8; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
.metric-table th {{ width: 220px; }}
.chart {{ margin: 20px 0; }}
img {{ width: 100%; max-width: 1000px; }}
.neg {{ color: #d62728; }}
.pos {{ color: #2ca02c; }}
.footer {{ margin-top: 40px; font-size: 12px; color: #888; border-top: 1px solid #eee; padding-top: 10px; }}
</style></head>
<body>

<h1>ARIA Performance Report</h1>
<p><strong>Run ID:</strong> {run_id}<br>
   <strong>Agent:</strong> {metrics.agent_name}<br>
   <strong>Bars analysed:</strong> {metrics.n_bars:,}</p>

<div class="grid">
<div>
<h2>Returns</h2>
<table class="metric-table">
{_format_metric_row("Final balance", f"${metrics.final_balance:,.2f}")}
{_format_metric_row("Total return", f"{metrics.total_return_pct:+.2f}%")}
{_format_metric_row("Annualised return", f"{metrics.annualised_return_pct:+.2f}%")}
{_format_metric_row("Sharpe ratio", metrics.sharpe, ".3f")}
{_format_metric_row("Sortino ratio", metrics.sortino, ".3f")}
{_format_metric_row("Calmar ratio", metrics.calmar, ".3f")}
</table>
</div>
<div>
<h2>Risk</h2>
<table class="metric-table">
{_format_metric_row("Max drawdown %", f"{metrics.max_drawdown_pct:.2f}%")}
{_format_metric_row("Max DD duration (bars)", metrics.max_drawdown_bars)}
{_format_metric_row("Profit factor", pf_str)}
{_format_metric_row("Expectancy / trade", f"${metrics.expectancy:.4f}")}
{_format_metric_row("Avg win / loss", f"${metrics.avg_win:.4f} / ${metrics.avg_loss:.4f}")}
{_format_metric_row("Largest win / loss", f"${metrics.largest_win:.4f} / ${metrics.largest_loss:.4f}")}
</table>
</div>
</div>

<div class="grid">
<div>
<h2>Trades</h2>
<table class="metric-table">
{_format_metric_row("Total trades", metrics.n_trades)}
{_format_metric_row("Wins / Losses", f"{metrics.n_wins} / {metrics.n_losses}")}
{_format_metric_row("Win rate", f"{metrics.win_rate_pct:.1f}%")}
{_format_metric_row("Avg holding (bars)", f"{metrics.avg_holding_bars:.1f}")}
</table>
</div>
<div>
<h2>Action Mix</h2>
<table class="metric-table">
{_format_metric_row("HOLD %", f"{metrics.pct_hold:.1f}%")}
{_format_metric_row("BUY %",  f"{metrics.pct_buy:.1f}%")}
{_format_metric_row("SELL %", f"{metrics.pct_sell:.1f}%")}
</table>
</div>
</div>

<h2>Per-Regime Breakdown</h2>
<table>
<tr><th>Regime</th><th>Trades</th><th>Win Rate</th><th>Avg PnL</th><th>PF</th><th>Total PnL</th></tr>
{regime_rows}
</table>

<h2>Equity Curve</h2>
<div class="chart">{f'<img src="data:image/png;base64,{eq_chart}" />' if eq_chart else '<em>No equity data</em>'}</div>

<h2>Drawdown</h2>
<div class="chart">{f'<img src="data:image/png;base64,{dd_chart}" />' if dd_chart else '<em>No drawdown data</em>'}</div>

<h2>Action Heatmap (by Regime)</h2>
<div class="chart">{f'<img src="data:image/png;base64,{heatmap}" />' if heatmap else '<em>No action data</em>'}</div>

<h2>Trade PnL Distribution</h2>
<div class="chart"><img src="data:image/png;base64,{pnl_hist}" /></div>

<div class="footer">
Generated by ARIA V1 PerformanceAnalyzer. Numbers computed from raw
trade and action records in the SQLite audit trail. No estimation,
no smoothing. Annualised metrics assume {BARS_PER_YEAR_M15:,} M15 bars/year.
</div>

</body></html>
"""

    if output_path is None:
        output_path = Path(db_path).parent / f"report_{run_id}.html"
    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def generate_comparison_html(db_path: Path, run_ids: List[str],
                             output_path: Optional[Path] = None) -> Path:
    """Side-by-side comparison table across multiple runs."""
    pa = PerformanceAnalyzer(db_path)
    rows = [pa.analyse(rid) for rid in run_ids]

    # Comparison table
    cmp_html = "<table><tr>"
    cmp_html += "<th>Agent</th><th>Return %</th><th>Ann %</th><th>Sharpe</th>"
    cmp_html += "<th>Sortino</th><th>MaxDD %</th><th>Trades</th><th>WinRate %</th><th>PF</th>"
    cmp_html += "</tr>"
    for m in rows:
        cls_ret = "pos" if m.total_return_pct > 0 else ("neg" if m.total_return_pct < 0 else "")
        pf_str = "inf" if math.isinf(m.profit_factor) else f"{m.profit_factor:.2f}"
        cmp_html += (
            f"<tr><td>{m.agent_name}</td>"
            f"<td class='{cls_ret}'>{m.total_return_pct:+.2f}%</td>"
            f"<td>{m.annualised_return_pct:+.2f}%</td>"
            f"<td>{m.sharpe:.3f}</td>"
            f"<td>{m.sortino:.3f}</td>"
            f"<td>{m.max_drawdown_pct:.2f}%</td>"
            f"<td>{m.n_trades}</td>"
            f"<td>{m.win_rate_pct:.1f}%</td>"
            f"<td>{pf_str}</td></tr>"
        )
    cmp_html += "</table>"

    # Overlaid equity curves
    fig, ax = plt.subplots(figsize=(10, 4))
    conn = sqlite3.connect(str(db_path))
    for m in rows:
        eq_rows = conn.execute(
            "SELECT equity FROM actions WHERE run_id = ? ORDER BY step", (m.run_id,)
        ).fetchall()
        eq = np.array([r[0] for r in eq_rows])
        if eq.size:
            ax.plot(eq, label=m.agent_name, linewidth=1.2)
    conn.close()
    ax.set_title("Equity Curves - All Runs")
    ax.set_xlabel("Bar")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    eq_overlay = _fig_to_b64(fig)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>ARIA Comparison Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 1100px; margin: 30px auto; padding: 0 20px; color: #222; }}
h1 {{ border-bottom: 2px solid #1f77b4; padding-bottom: 6px; }}
h2 {{ color: #1f77b4; }}
table {{ border-collapse: collapse; margin: 10px 0; width: 100%; }}
th, td {{ padding: 6px 12px; text-align: left; border-bottom: 1px solid #ddd; }}
th {{ background: #f4f6f8; }}
.pos {{ color: #2ca02c; font-weight: 600; }}
.neg {{ color: #d62728; font-weight: 600; }}
img {{ width: 100%; max-width: 1000px; }}
</style></head>
<body>

<h1>ARIA Multi-Run Comparison</h1>
<p>{len(rows)} runs compared.</p>

<h2>Summary</h2>
{cmp_html}

<h2>Equity Curves (Overlaid)</h2>
<img src="data:image/png;base64,{eq_overlay}" />

</body></html>
"""

    if output_path is None:
        output_path = Path(db_path).parent / "comparison_report.html"
    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")
    return output_path
