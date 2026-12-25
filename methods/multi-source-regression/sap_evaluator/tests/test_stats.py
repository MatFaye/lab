"""Student t, ranks, correlation and pair counts."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from sap_evaluator.protocol import T_CRIT_REFERENCE
from sap_evaluator.stats import (
    PairCounts,
    is_constant,
    kendall_tau_b,
    median_midpoint,
    midranks,
    pair_counts,
    regularized_incomplete_beta,
    spearman,
    student_t_cdf,
    student_t_ppf,
)


def test_t_critical_matches_plan_value() -> None:
    t = student_t_ppf(0.9875, 8)
    assert abs(t - T_CRIT_REFERENCE) < 5e-9
    assert abs(student_t_cdf(t, 8) - 0.9875) < 1e-14


@pytest.mark.parametrize("df", [1, 2, 3, 7, 8, 30, 250])
@pytest.mark.parametrize("p", [0.0125, 0.025, 0.5, 0.9, 0.975, 0.9875, 0.999])
def test_t_ppf_matches_scipy(df: int, p: float) -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    # Some SciPy 1.13 PPF values miss the reference tolerance. Independently
    # invert its CDF instead. Keep the original comparison tolerance and
    # check the inverse against the requested probability as well.
    optimize = pytest.importorskip("scipy.optimize")
    expected = optimize.brentq(
        lambda q: scipy_stats.t.cdf(q, df) - p, -1024, 1024, xtol=1e-14
    )
    assert scipy_stats.t.cdf(student_t_ppf(p, df), df) == pytest.approx(p, abs=2e-13)
    assert student_t_ppf(p, df) == pytest.approx(expected, rel=1e-11, abs=1e-12)


@pytest.mark.parametrize("t", [-6.0, -2.75, -0.3, 0.0, 0.4, 1.96, 2.75152360, 10.0])
def test_t_cdf_matches_scipy(t: float) -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    for df in (1, 5, 8, 40):
        assert student_t_cdf(t, df) == pytest.approx(float(scipy_stats.t.cdf(t, df)), abs=1e-13)


def test_t_symmetry_and_validation() -> None:
    assert student_t_ppf(0.5, 8) == 0.0
    assert student_t_ppf(0.0125, 8) == pytest.approx(-student_t_ppf(0.9875, 8), abs=1e-15)
    assert student_t_cdf(math.inf, 3) == 1.0
    assert student_t_cdf(-math.inf, 3) == 0.0
    assert math.isnan(student_t_cdf(math.nan, 3))
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            student_t_ppf(bad, 8)
    with pytest.raises(ValueError):
        student_t_ppf(0.9, 0)
    with pytest.raises(ValueError):
        regularized_incomplete_beta(0.5, -1.0, 1.0)
    with pytest.raises(ValueError):
        regularized_incomplete_beta(1.5, 1.0, 1.0)


def test_incomplete_beta_closed_forms() -> None:
    # I_x(1, 1) = x and I_x(a, 1) = x^a.
    for x in (0.0, 0.1, 0.5, 0.9, 1.0):
        assert regularized_incomplete_beta(x, 1.0, 1.0) == pytest.approx(x, abs=1e-15)
        assert regularized_incomplete_beta(x, 3.0, 1.0) == pytest.approx(x**3, abs=1e-15)


def test_midranks_average_ties() -> None:
    np.testing.assert_allclose(midranks([10, 20, 20, 5, 20]), [2.0, 4.0, 4.0, 1.0, 4.0])
    assert midranks([]).size == 0


def test_spearman_defined_and_undefined_cases() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([5, 5, 5], [1, 2, 3]) is None  # constant predictor: NA, never 0
    assert spearman([1, 2, 3], [7, 7, 7]) is None
    assert spearman([1], [2]) is None
    assert spearman([1, math.nan], [1, 2]) is None
    with pytest.raises(ValueError):
        spearman([1, 2], [1, 2, 3])


def test_spearman_matches_scipy_with_ties() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    x = rng.integers(0, 5, 60).astype(float)
    y = x + rng.integers(0, 3, 60)
    expected = float(scipy_stats.spearmanr(x, y).statistic)
    assert spearman(x, y) == pytest.approx(expected, abs=1e-12)


def _brute_counts(y: list[float], p: list[float]) -> PairCounts:
    c = d = tp = ty = tb = 0
    for i, j in itertools.combinations(range(len(y)), 2):
        sy = (y[j] > y[i]) - (y[j] < y[i])
        sp = (p[j] > p[i]) - (p[j] < p[i])
        if sy == 0 and sp == 0:
            tb += 1
        elif sy == 0:
            ty += 1
        elif sp == 0:
            tp += 1
        elif sy == sp:
            c += 1
        else:
            d += 1
    n = len(y)
    return PairCounts(n, n * (n - 1) // 2, c, d, tp, ty, tb)


@pytest.mark.parametrize("block", [1, 3, 7, 1024])
def test_pair_counts_match_brute_force(block: int) -> None:
    rng = np.random.default_rng(11)
    for _ in range(5):
        n = int(rng.integers(2, 30))
        y = rng.integers(0, 4, n).astype(float).tolist()
        p = rng.integers(0, 4, n).astype(float).tolist()
        assert pair_counts(y, p, block=block) == _brute_counts(y, p)


def test_concordance_of_constant_score_is_half() -> None:
    counts = pair_counts([1.0, 2.0, 3.0, 3.0], [7.0, 7.0, 7.0, 7.0])
    assert counts.concordance == 0.5
    assert pair_counts([2.0, 2.0], [1.0, 2.0]).concordance is None


def test_kendall_tau_b_matches_scipy() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(5)
    y = rng.integers(0, 6, 80).astype(float)
    p = y + rng.integers(-2, 3, 80)
    expected = float(scipy_stats.kendalltau(p, y).statistic)
    assert kendall_tau_b(pair_counts(y, p)) == pytest.approx(expected, abs=1e-12)
    assert kendall_tau_b(pair_counts([1.0, 2.0], [3.0, 3.0])) is None


def test_median_midpoint_and_is_constant() -> None:
    assert median_midpoint([0.0, 10.0]) == 5.0
    assert median_midpoint([3.0, 1.0, 2.0]) == 2.0
    with pytest.raises(ValueError):
        median_midpoint([])
    assert is_constant([2.0, 2.0])
    assert not is_constant([2.0, 2.5])
