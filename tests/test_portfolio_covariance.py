"""Pillar 10 covariance estimators: PSD checks, EWMA by hand, shrinkage equal to scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.errors import EmptySeriesError, InvalidParameterError, MissingValuesError
from quant_research.portfolio import covariance as cv
from quant_research.portfolio.errors import NotPositiveSemidefiniteError, SingularCovarianceError
from quant_research.portfolio.means import bayes_stein_mean

sk = pytest.importorskip("sklearn.covariance")  # test-only reference (via vectorbt today)


def _returns(n: int, p: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(p, p))
    return rng.normal(size=(n, p)) @ a * 0.01 + 0.001


@pytest.mark.parametrize(("n", "p"), [(60, 16), (24, 16), (10, 16), (500, 5), (30, 2)])
def test_ledoit_wolf_matches_scikit_learn(n: int, p: int) -> None:
    x = _returns(n, p, seed=n + p)
    ours = cv.ledoit_wolf(x)
    ref_cov, ref_shrink = sk.ledoit_wolf(x)
    assert ours.shrinkage == pytest.approx(ref_shrink, abs=1e-12)
    np.testing.assert_allclose(ours.covariance, ref_cov, rtol=1e-10, atol=1e-16)


@pytest.mark.parametrize(("n", "p"), [(60, 16), (24, 16), (10, 16), (500, 5), (30, 2)])
def test_oas_matches_scikit_learn(n: int, p: int) -> None:
    x = _returns(n, p, seed=3 * n + p)
    ours = cv.oas(x)
    ref_cov, ref_shrink = sk.oas(x)
    assert ours.shrinkage == pytest.approx(ref_shrink, abs=1e-12)
    np.testing.assert_allclose(ours.covariance, ref_cov, rtol=1e-10, atol=1e-16)


def test_shrinkage_makes_a_singular_sample_covariance_invertible() -> None:
    x = _returns(10, 16)  # fewer periods than assets: the sample covariance is singular
    with pytest.raises(SingularCovarianceError):
        cv.cholesky(cv.sample_cov(x))
    for est in (cv.ledoit_wolf(x), cv.oas(x)):
        assert 0.0 < est.shrinkage <= 1.0
        cv.cholesky(est.covariance)  # does not raise


def test_shrinkage_vanishes_with_lots_of_data() -> None:
    x = _returns(200_000, 4, seed=7)
    assert cv.ledoit_wolf(x).shrinkage < 1e-3
    assert cv.oas(x).shrinkage < 1e-3


def test_sample_and_ml_covariance_divisors() -> None:
    x = _returns(40, 3)
    np.testing.assert_allclose(cv.sample_cov(x), np.cov(x, rowvar=False, ddof=1))
    np.testing.assert_allclose(cv.ml_cov(x), np.cov(x, rowvar=False, ddof=0))


def test_ewma_equals_the_weighted_sum_by_hand() -> None:
    x = _returns(5, 2)
    lam = 0.9
    w = np.array([lam**4, lam**3, lam**2, lam, 1.0])
    expected = sum(wi * np.outer(r, r) for wi, r in zip(w, x, strict=True)) / w.sum()
    np.testing.assert_allclose(cv.ewma_cov(x, lam), expected, rtol=1e-12)
    with pytest.raises(InvalidParameterError):
        cv.ewma_cov(x, 1.0)


def test_psd_check_rejects_bad_matrices() -> None:
    with pytest.raises(NotPositiveSemidefiniteError, match="negative eigenvalue"):
        cv.check_covariance([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(NotPositiveSemidefiniteError, match="symmetric"):
        cv.check_covariance([[1.0, 0.5], [0.4, 1.0]])
    with pytest.raises(NotPositiveSemidefiniteError, match="square"):
        cv.check_covariance(np.ones((2, 3)))
    with pytest.raises(NotPositiveSemidefiniteError, match="NaN"):
        cv.check_covariance([[1.0, np.nan], [np.nan, 1.0]])
    # a rank-one matrix with rounding noise is semidefinite, so it passes
    v = np.array([1.0, 2.0, 3.0])
    cv.check_covariance(np.outer(v, v) + 1e-17)


def test_returns_are_validated() -> None:
    with pytest.raises(MissingValuesError):
        cv.sample_cov([[0.1, np.nan], [0.2, 0.3]])
    with pytest.raises(EmptySeriesError):
        cv.sample_cov(np.zeros((1, 3)))


def test_solve_matches_the_inverse() -> None:
    m = cv.sample_cov(_returns(100, 4))
    b = np.array([1.0, -2.0, 0.5, 3.0])
    np.testing.assert_allclose(cv.solve(m, b), np.linalg.inv(m) @ b, rtol=1e-9)


def test_bayes_stein_shrinks_towards_the_min_variance_mean() -> None:
    x = _returns(120, 5, seed=11)
    bs = bayes_stein_mean(x)
    assert 0.0 < bs.shrinkage < 1.0
    mu = x.mean(axis=0)
    np.testing.assert_allclose(bs.mean, (1 - bs.shrinkage) * mu + bs.shrinkage * bs.target)
    # equal sample means: nothing to shrink away from, so phi = 1 and the mean is unchanged
    eq = x - x.mean(axis=0) + 0.002
    flat = bayes_stein_mean(eq)
    assert flat.shrinkage == pytest.approx(1.0)
    np.testing.assert_allclose(flat.mean, 0.002)
    with pytest.raises(EmptySeriesError):
        bayes_stein_mean(x[:7])
