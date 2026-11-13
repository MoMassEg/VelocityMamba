"""
metrics/statistics.py
--------------------
Statistical hypothesis testing and confidence intervals for 5-seed benchmark evaluation.
Includes Student's t 95% CI, Cohen's d, paired t-test, Welch's t-test, and Wilcoxon signed-rank test.
"""

import math
from typing import List, Tuple, Dict, Any
import numpy as np

try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _t_crit(n: int) -> float:
    """Two-tailed critical value for Student's t-distribution at alpha=0.05."""
    _tbl = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
    if HAS_SCIPY:
        try:
            return float(scipy_stats.t.ppf(0.975, df=n - 1))
        except Exception:
            pass
    return _tbl.get(n, 1.96)


def ci95(vals: List[float]) -> Tuple[float, float]:
    """Compute (mean, 95% margin of error) for a list of values."""
    a = np.array(vals, dtype=float)
    n = len(a)
    m = float(np.mean(a))
    if n < 2:
        return m, 0.0
    se = float(np.std(a, ddof=1) / math.sqrt(n))
    return m, se * _t_crit(n)


def full_stats(vals: List[float]) -> Dict[str, Any]:
    """Compute complete descriptive statistics (mean, std, 95% CI, best, worst, count)."""
    a = np.array(vals, dtype=float)
    m, ci_h = ci95(vals)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "ci95_lo": m - ci_h,
        "ci95_hi": m + ci_h,
        "best": float(np.min(a)),
        "worst": float(np.max(a)),
        "n": len(vals)
    }


def cohens_d(a: List[float], b: List[float]) -> float:
    """Compute Cohen's d effect size between two groups."""
    a_arr = np.array(a, dtype=float)
    b_arr = np.array(b, dtype=float)
    pooled = math.sqrt((np.var(a_arr, ddof=1) + np.var(b_arr, ddof=1)) / 2.0)
    return float((np.mean(a_arr) - np.mean(b_arr)) / pooled) if pooled > 1e-10 else float("nan")


def ttest_paired(a: List[float], b: List[float]) -> Tuple[float, float]:
    """Perform a paired two-sample Student's t-test."""
    if not HAS_SCIPY or len(a) < 2:
        return float("nan"), float("nan")
    try:
        t, p = scipy_stats.ttest_rel(a, b)
        return float(t), float(p)
    except Exception:
        return float("nan"), float("nan")


def ttest_welch(a: List[float], b: List[float]) -> Tuple[float, float]:
    """Perform Welch's t-test (unequal variances assumed)."""
    if not HAS_SCIPY or len(a) < 2:
        return float("nan"), float("nan")
    try:
        t, p = scipy_stats.ttest_ind(a, b, equal_var=False)
        return float(t), float(p)
    except Exception:
        return float("nan"), float("nan")


def wilcoxon_test(a: List[float], b: List[float]) -> Tuple[float, float]:
    """Perform Wilcoxon signed-rank test for paired samples."""
    if not HAS_SCIPY or len(a) < 3:
        return float("nan"), float("nan")
    try:
        t, p = scipy_stats.wilcoxon(a, b)
        return float(t), float(p)
    except Exception:
        return float("nan"), float("nan")
