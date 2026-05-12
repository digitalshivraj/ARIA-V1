"""
ARIA V1 - Statistical Significance Tests

Per ARIA_PHILOSOPHY.md Principle 4 (Statistical Significance):
- Bootstrap CIs on every metric we report
- Two-sample tests when comparing agents
- Multiple-testing correction when comparing against multiple baselines
- Sharpe significance tests (Lo 2002, Bailey/Lopez de Prado PSR)

A single backtest number means nothing without one of these tests
saying it is unlikely to be random noise.

References:
- Lo, A. W. (2002). The Statistics of Sharpe Ratios.
- Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
- Politis, D. N. and Romano, J. P. (1994). The Stationary Bootstrap.
"""
import math
import sqlite3
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
from scipy import stats


BARS_PER_YEAR_M15 = 24000


# ----------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------
@dataclass
class CIResult:
    metric: str
    point_estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    n_bootstrap: int

    def __str__(self):
        return (f"{self.metric}: {self.point_estimate:.4f} "
                f"[{self.ci_low:.4f}, {self.ci_high:.4f}] "
                f"({int(self.confidence * 100)}% CI, n_boot={self.n_bootstrap})")


@dataclass
class CompareResult:
    agent_a: str
    agent_b: str
    metric: str
    mean_a: float
    mean_b: float
    diff: float
    p_welch: float
    p_mannwhitney: float
    p_bootstrap: float
    n_a: int
    n_b: int
    significant_at_05: bool

    def __str__(self):
        marker = " ***" if self.significant_at_05 else ""
        return (f"{self.agent_a} vs {self.agent_b} ({self.metric}): "
                f"diff = {self.diff:+.4f}  "
                f"p_welch={self.p_welch:.4f}  "
                f"p_mw={self.p_mannwhitney:.4f}  "
                f"p_boot={self.p_bootstrap:.4f}{marker}")


@dataclass
class SharpeSignificance:
    agent: str
    sharpe: float
    n_obs: int
    p_value_lo: float
    psr: float
    sharpe_se: float
    sharpe_ci_low: float
    sharpe_ci_high: float
    significant_at_05: bool


# ----------------------------------------------------------------------
# Bootstrap utilities
# ----------------------------------------------------------------------
def _bootstrap_resample(arr: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Standard non-parametric bootstrap. Returns (n_boot,) statistic samples."""
    n = arr.size
    idx = rng.integers(0, n, size=(n_boot, n))
    return arr[idx]


def bootstrap_ci(arr: np.ndarray, statistic_fn, n_boot: int = 10000,
                 confidence: float = 0.95, seed: int = 42,
                 metric_name: str = "metric") -> CIResult:
    """Generic bootstrap CI for any statistic."""
    arr = np.asarray(arr, dtype=float)
    if arr.size < 2:
        return CIResult(metric_name, 0.0, 0.0, 0.0, confidence, n_boot)

    rng = np.random.default_rng(seed)
    resamples = _bootstrap_resample(arr, n_boot, rng)
    stats_boot = np.array([statistic_fn(r) for r in resamples])
    alpha = (1 - confidence) / 2
    lo = float(np.quantile(stats_boot, alpha))
    hi = float(np.quantile(stats_boot, 1 - alpha))
    point = float(statistic_fn(arr))
    return CIResult(metric_name, point, lo, hi, confidence, n_boot)


# ----------------------------------------------------------------------
# Specific bootstrap CIs
# ----------------------------------------------------------------------
def bootstrap_sharpe_ci(returns: np.ndarray, bars_per_year=BARS_PER_YEAR_M15,
                        n_boot: int = 10000, confidence: float = 0.95,
                        seed: int = 42) -> CIResult:
    def sharpe(r):
        sd = np.std(r, ddof=1)
        if sd < 1e-12:
            return 0.0
        return float(np.mean(r) / sd * math.sqrt(bars_per_year))
    return bootstrap_ci(returns, sharpe, n_boot, confidence, seed, "sharpe")


def bootstrap_mean_pnl_ci(pnls: np.ndarray, n_boot: int = 10000,
                          confidence: float = 0.95, seed: int = 42) -> CIResult:
    return bootstrap_ci(pnls, np.mean, n_boot, confidence, seed, "mean_pnl")


def bootstrap_win_rate_ci(pnls: np.ndarray, n_boot: int = 10000,
                          confidence: float = 0.95, seed: int = 42) -> CIResult:
    def wr(r):
        return float((r > 0).mean()) if r.size else 0.0
    return bootstrap_ci(pnls, wr, n_boot, confidence, seed, "win_rate")


def bootstrap_total_pnl_ci(pnls: np.ndarray, n_boot: int = 10000,
                           confidence: float = 0.95, seed: int = 42) -> CIResult:
    return bootstrap_ci(pnls, np.sum, n_boot, confidence, seed, "total_pnl")


# ----------------------------------------------------------------------
# Two-sample comparison
# ----------------------------------------------------------------------
def compare_pnl_distributions(pnls_a: np.ndarray, pnls_b: np.ndarray,
                              agent_a: str, agent_b: str,
                              n_boot: int = 10000, seed: int = 42) -> CompareResult:
    """
    Compares per-trade PnL means using three tests:
    - Welch's t-test (parametric, unequal variance)
    - Mann-Whitney U  (non-parametric, distribution-free)
    - Bootstrap p-value of mean difference (most robust for skewed PnLs)
    """
    pnls_a = np.asarray(pnls_a, dtype=float)
    pnls_b = np.asarray(pnls_b, dtype=float)

    if pnls_a.size < 2 or pnls_b.size < 2:
        return CompareResult(agent_a, agent_b, "mean_pnl",
                             float(np.mean(pnls_a)) if pnls_a.size else 0.0,
                             float(np.mean(pnls_b)) if pnls_b.size else 0.0,
                             0.0, 1.0, 1.0, 1.0,
                             pnls_a.size, pnls_b.size, False)

    mean_a = float(np.mean(pnls_a))
    mean_b = float(np.mean(pnls_b))
    diff = mean_a - mean_b

    # Welch's t-test
    t_stat, p_welch = stats.ttest_ind(pnls_a, pnls_b, equal_var=False)

    # Mann-Whitney U
    try:
        u_stat, p_mw = stats.mannwhitneyu(pnls_a, pnls_b, alternative="two-sided")
    except ValueError:
        p_mw = 1.0

    # Bootstrap p-value: how often does a permuted shuffle produce |diff| >= observed?
    rng = np.random.default_rng(seed)
    combined = np.concatenate([pnls_a, pnls_b])
    n_a = pnls_a.size
    extreme = 0
    for _ in range(n_boot):
        rng.shuffle(combined)
        shuffled_diff = float(np.mean(combined[:n_a]) - np.mean(combined[n_a:]))
        if abs(shuffled_diff) >= abs(diff):
            extreme += 1
    p_boot = (extreme + 1) / (n_boot + 1)

    return CompareResult(
        agent_a=agent_a, agent_b=agent_b, metric="mean_pnl",
        mean_a=mean_a, mean_b=mean_b, diff=diff,
        p_welch=float(p_welch), p_mannwhitney=float(p_mw),
        p_bootstrap=float(p_boot),
        n_a=int(pnls_a.size), n_b=int(pnls_b.size),
        significant_at_05=bool(p_welch < 0.05 and p_boot < 0.05),
    )


# ----------------------------------------------------------------------
# Sharpe significance tests
# ----------------------------------------------------------------------
def sharpe_significance(returns: np.ndarray, agent_name: str = "agent",
                        bars_per_year=BARS_PER_YEAR_M15,
                        n_boot: int = 10000, seed: int = 42) -> SharpeSignificance:
    """
    Tests whether observed Sharpe is statistically different from zero.
    Uses Lo (2002) asymptotic SE plus Probabilistic Sharpe Ratio (PSR).
    """
    returns = np.asarray(returns, dtype=float)
    n = returns.size
    if n < 30:
        return SharpeSignificance(
            agent=agent_name, sharpe=0.0, n_obs=int(n),
            p_value_lo=1.0, psr=0.0, sharpe_se=0.0,
            sharpe_ci_low=0.0, sharpe_ci_high=0.0,
            significant_at_05=False,
        )

    mu = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    if sd < 1e-12:
        return SharpeSignificance(
            agent=agent_name, sharpe=0.0, n_obs=int(n),
            p_value_lo=1.0, psr=0.0, sharpe_se=0.0,
            sharpe_ci_low=0.0, sharpe_ci_high=0.0,
            significant_at_05=False,
        )

    sharpe_per_bar = mu / sd
    sharpe_annual = sharpe_per_bar * math.sqrt(bars_per_year)

    # Lo (2002) asymptotic SE for Sharpe (assuming IID)
    skew = float(stats.skew(returns))
    kurt = float(stats.kurtosis(returns, fisher=True))  # excess kurtosis
    se_per_bar = math.sqrt((1 + 0.5 * sharpe_per_bar ** 2
                            - skew * sharpe_per_bar
                            + (kurt / 4.0) * sharpe_per_bar ** 2) / n)
    se_annual = se_per_bar * math.sqrt(bars_per_year)

    # Two-sided z-test against H0: sharpe = 0
    z = sharpe_per_bar / se_per_bar if se_per_bar > 0 else 0.0
    p_lo = 2 * (1 - stats.norm.cdf(abs(z)))

    # Probabilistic Sharpe Ratio (Bailey/Lopez de Prado): P(SR > 0 | observed)
    psr_z = sharpe_per_bar * math.sqrt(n - 1) / math.sqrt(
        1 - skew * sharpe_per_bar + ((kurt - 1) / 4.0) * sharpe_per_bar ** 2
        if (1 - skew * sharpe_per_bar + ((kurt - 1) / 4.0) * sharpe_per_bar ** 2) > 0
        else 1.0
    )
    psr = float(stats.norm.cdf(psr_z))

    return SharpeSignificance(
        agent=agent_name, sharpe=sharpe_annual, n_obs=int(n),
        p_value_lo=float(p_lo), psr=psr, sharpe_se=se_annual,
        sharpe_ci_low=sharpe_annual - 1.96 * se_annual,
        sharpe_ci_high=sharpe_annual + 1.96 * se_annual,
        significant_at_05=bool(p_lo < 0.05),
    )


# ----------------------------------------------------------------------
# Multiple comparison correction
# ----------------------------------------------------------------------
def bonferroni_correction(p_values: List[float]) -> List[float]:
    """Multiply each p-value by k (# tests). Conservative."""
    k = len(p_values)
    return [min(p * k, 1.0) for p in p_values]


def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Returns a boolean list indicating which p-values are significant
    after BH correction at level alpha. Controls FDR (less conservative).
    """
    n = len(p_values)
    if n == 0:
        return []
    ranked = sorted(enumerate(p_values), key=lambda x: x[1])
    threshold = [(i + 1) / n * alpha for i in range(n)]
    significant = [False] * n
    # find largest k such that p_(k) <= (k/n)*alpha
    largest_k = -1
    for k, (orig_idx, p) in enumerate(ranked):
        if p <= threshold[k]:
            largest_k = k
    if largest_k >= 0:
        for k in range(largest_k + 1):
            significant[ranked[k][0]] = True
    return significant


# ----------------------------------------------------------------------
# DB integration: pull what we need from TradeLogger
# ----------------------------------------------------------------------
def fetch_trade_pnls(db_path: Path, run_id: str) -> np.ndarray:
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT net_pnl FROM trades WHERE run_id = ?", (run_id,)
        ).fetchall()
    return np.array([r[0] for r in rows], dtype=float)


def fetch_bar_returns(db_path: Path, run_id: str) -> np.ndarray:
    """Bar-level returns from equity series. Used for Sharpe significance."""
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT equity FROM actions WHERE run_id = ? ORDER BY step", (run_id,)
        ).fetchall()
    equity = np.array([r[0] for r in rows], dtype=float)
    if equity.size < 2:
        return np.array([])
    return np.diff(equity) / equity[:-1]


# ----------------------------------------------------------------------
# Top-level convenience: full statistical evaluation of an agent
# ----------------------------------------------------------------------
def full_statistical_evaluation(db_path: Path, agent_run_id: str,
                                baseline_run_ids: List[str],
                                n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    """
    Runs the full Phase 5.5 statistical evaluation of one agent against
    a list of baseline runs.

    Returns dict with:
      - sharpe_significance: SharpeSignificance for the agent
      - bootstrap_cis: {metric: CIResult} for the agent
      - comparisons:   [CompareResult] one per baseline
      - corrected:     {bonferroni_p: [...], bh_significant: [...]}
    """
    agent_pnls = fetch_trade_pnls(db_path, agent_run_id)
    agent_returns = fetch_bar_returns(db_path, agent_run_id)

    # Bootstrap CIs on agent
    cis = {
        "mean_pnl":   bootstrap_mean_pnl_ci(agent_pnls,   n_boot=n_boot, seed=seed),
        "win_rate":   bootstrap_win_rate_ci(agent_pnls,   n_boot=n_boot, seed=seed),
        "total_pnl":  bootstrap_total_pnl_ci(agent_pnls,  n_boot=n_boot, seed=seed),
        "sharpe":     bootstrap_sharpe_ci(agent_returns,  n_boot=n_boot, seed=seed),
    }
    sharpe_test = sharpe_significance(agent_returns, agent_name=agent_run_id,
                                      n_boot=n_boot, seed=seed)

    # Pairwise comparisons vs baselines
    comparisons = []
    for b in baseline_run_ids:
        b_pnls = fetch_trade_pnls(db_path, b)
        cmp = compare_pnl_distributions(agent_pnls, b_pnls,
                                        agent_a=agent_run_id, agent_b=b,
                                        n_boot=n_boot, seed=seed)
        comparisons.append(cmp)

    # Multiple comparison correction on the bootstrap p-values
    p_boots = [c.p_bootstrap for c in comparisons]
    bonf = bonferroni_correction(p_boots)
    bh = benjamini_hochberg(p_boots, alpha=0.05)

    return {
        "agent_run_id": agent_run_id,
        "sharpe_significance": sharpe_test,
        "bootstrap_cis": cis,
        "comparisons": comparisons,
        "corrected": {
            "bonferroni_p": bonf,
            "bh_significant": bh,
            "any_significant_after_correction": any(bh),
        },
    }


def print_full_evaluation(result: Dict[str, Any]):
    """Human-readable report."""
    print(f"\n{'=' * 80}")
    print(f"  STATISTICAL EVALUATION: {result['agent_run_id']}")
    print(f"{'=' * 80}")

    ss = result["sharpe_significance"]
    print(f"\nSharpe significance:")
    print(f"  Annualised Sharpe : {ss.sharpe:.3f}")
    print(f"  Standard error    : {ss.sharpe_se:.3f}")
    print(f"  95% CI            : [{ss.sharpe_ci_low:.3f}, {ss.sharpe_ci_high:.3f}]")
    print(f"  p-value (Lo 2002) : {ss.p_value_lo:.4f}")
    print(f"  PSR P(SR > 0)     : {ss.psr:.4f}")
    print(f"  Significant @ 5%  : {'YES' if ss.significant_at_05 else 'NO'}")

    print(f"\nBootstrap 95% confidence intervals:")
    for ci in result["bootstrap_cis"].values():
        print(f"  {ci}")

    print(f"\nPairwise comparisons vs baselines:")
    print(f"  {'Comparison':<60} {'p_boot':>8} {'sig?':>6}")
    print(f"  {'-' * 60} {'-' * 8} {'-' * 6}")
    for cmp, bh_sig in zip(result["comparisons"], result["corrected"]["bh_significant"]):
        marker = " (BH)" if bh_sig else ""
        sig = "YES" if cmp.significant_at_05 else "no"
        label = f"{cmp.agent_a}  vs  {cmp.agent_b}"
        print(f"  {label[:60]:<60} {cmp.p_bootstrap:>8.4f} {sig:>6}{marker}")

    bh_any = result["corrected"]["any_significant_after_correction"]
    print(f"\nMultiple comparison correction:")
    print(f"  Any baseline beaten at 5% after Benjamini-Hochberg: "
          f"{'YES' if bh_any else 'NO'}")
