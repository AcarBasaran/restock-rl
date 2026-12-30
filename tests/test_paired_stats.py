"""src/paired_stats.py against textbook values."""
import math

import numpy as np
import pytest

from src import paired_stats as ps


@pytest.mark.parametrize("t, df, p", [
    (2.0, 10, 0.07339),          # Student t, two-sided
    (2.228138852, 10, 0.05),     # 97.5% quantile, df 10
    (2.009575237, 49, 0.05),     # 97.5% quantile, df 49
    (1.0, 1, 0.5),               # Cauchy: P(|T| > 1) = 1/2
    (0.0, 20, 1.0),
])
def test_t_p_values(t, df, p):
    assert ps.t_two_sided_p(t, df) == pytest.approx(p, abs=5e-5)


def test_betainc_symmetry():
    assert ps.betainc(2.5, 1.5, 0.3) == pytest.approx(1 - ps.betainc(1.5, 2.5, 0.7), abs=1e-12)


def test_paired_t_test():
    d = np.array([1.0, 2.0, 3.0, 4.0])
    r = ps.paired_t_test(d)
    assert r["t"] == pytest.approx(2.5 / (np.std(d, ddof=1) / 2))
    assert r["df"] == 3


def test_wilcoxon_hand_computed():
    # ranks 1..6, W+ = 15, mean 10.5, var 6*7*13/24 = 22.75, continuity 0.5
    r = ps.wilcoxon_signed_rank(np.array([1.0, 2.0, 3.0, 4.0, 5.0, -6.0]))
    assert r["w_plus"] == 15
    z = (15 - 10.5 - 0.5) / math.sqrt(22.75)
    assert r["z"] == pytest.approx(z)
    assert r["p_two_sided"] == pytest.approx(math.erfc(z / math.sqrt(2)))


def test_wilcoxon_drops_zeros_and_averages_ties():
    r = ps.wilcoxon_signed_rank(np.array([0.0, 1.0, -1.0, 2.0]))
    assert r["n_nonzero"] == 3
    assert r["w_plus"] == pytest.approx(1.5 + 3)  # |1| tie -> ranks 1.5, 1.5; 2 -> rank 3


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean():
    d = np.random.default_rng(1).normal(5, 2, size=50)
    a, b = ps.bootstrap_ci(d), ps.bootstrap_ci(d)
    assert a == b
    assert a["low"] < d.mean() < a["high"]
