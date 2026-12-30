"""Paired statistics over years: paired t-test, Wilcoxon signed-rank test and bootstrap CI.

Supplementary to D27, which reports the seed spread and the paired per-year difference
without a formal test. Uses only numpy and the standard library (scipy is not a project
dependency). Applied to saved per-year results only; nothing is evaluated here.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value of Student's t with df degrees of freedom."""
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def paired_t_test(d: np.ndarray) -> dict[str, float]:
    d = np.asarray(d, dtype=float)
    n = len(d)
    sd = float(d.std(ddof=1))
    t = float(d.mean() / (sd / math.sqrt(n)))
    return {"t": t, "df": n - 1, "p_two_sided": t_two_sided_p(t, n - 1)}


def wilcoxon_signed_rank(d: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test, normal approximation with tie and continuity corrections.

    Zero differences are dropped (Wilcoxon's method). Ranks of |d| are averaged over ties.
    """
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = len(d)
    order = np.argsort(np.abs(d), kind="mergesort")
    ranks = np.empty(n)
    absd = np.abs(d)[order]
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1] == absd[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = float(ranks[d > 0].sum())
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    z = (abs(w_plus - mean) - 0.5) / math.sqrt(var)
    z = math.copysign(max(z, 0.0), w_plus - mean)
    return {"w_plus": w_plus, "n_nonzero": n, "z": z, "p_two_sided": math.erfc(abs(z) / math.sqrt(2.0))}


def bootstrap_ci(d: np.ndarray, n_boot: int = 10000, level: float = 0.95, rng_seed: int = 0) -> dict[str, float]:
    """Percentile bootstrap CI of the mean, resampling years with replacement (fixed RNG seed)."""
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(rng_seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"low": float(lo), "high": float(hi), "level": level, "n_boot": n_boot, "rng_seed": rng_seed}


def summarize_difference(d: np.ndarray) -> dict[str, Any]:
    d = np.asarray(d, dtype=float)
    return {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "n_years": len(d),
            "years_better": int((d > 0).sum()), "t_test": paired_t_test(d),
            "wilcoxon": wilcoxon_signed_rank(d), "bootstrap_95": bootstrap_ci(d)}


def format_p(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"
