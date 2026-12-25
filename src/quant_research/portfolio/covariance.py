"""Covariance estimators for portfolio construction, with explicit PSD checks.

Inputs are a (periods, assets) array of simple returns (ADR-0051: portfolio returns are
weighted sums of simple returns). Outputs are covariance matrices in the same units per period;
nothing is annualised here.

* ``sample_cov``: the unbiased sample covariance (divisor n - 1).
* ``ewma_cov``: RiskMetrics exponentially weighted covariance around a zero mean, lambda 0.94
  by default (ADR-0005, ADR-0061). The value uses every row given, so a caller that forecasts
  must pass only the rows known at the decision.
* ``ledoit_wolf``: linear shrinkage of the maximum-likelihood covariance (divisor n, demeaned)
  towards a scaled identity mu I, mu = trace / p, with the Ledoit and Wolf (2004, Journal of
  Multivariate Analysis) intensity. This is the identity target, not the constant-correlation
  target of their "Honey, I shrunk" paper. Matches ``sklearn.covariance.ledoit_wolf``.
* ``oas``: oracle approximating shrinkage (Chen, Wiesel, Eldar and Hero 2010) towards the same
  target, in the form scikit-learn implements, which drops a 2 / p factor from the paper's
  Eq. 23 (ADR-0051). Matches ``sklearn.covariance.oas``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.portfolio.errors import NotPositiveSemidefiniteError, SingularCovarianceError

FloatArray = npt.NDArray[np.float64]

SYMMETRY_TOL = 1e-10  # relative to the largest absolute entry
PSD_TOL = 1e-10  # a negative eigenvalue smaller than this times the largest is rounding
EWMA_LAMBDA = 0.94


@dataclass(frozen=True)
class ShrunkCovariance:
    """A shrunk covariance and the shrinkage intensity in [0, 1] that produced it."""

    covariance: FloatArray
    shrinkage: float


def check_returns(returns: npt.ArrayLike, min_rows: int = 2) -> FloatArray:
    """A finite (periods, assets) float array with at least ``min_rows`` rows, or an error."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2:
        raise MisalignedDataError("returns must be a 2-d array (periods, assets)")
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise EmptySeriesError("returns are empty")
    if not np.isfinite(x).all():
        raise MissingValuesError("returns contain NaN or infinite values")
    if x.shape[0] < min_rows:
        raise EmptySeriesError(f"need at least {min_rows} periods, got {x.shape[0]}")
    return x


def check_covariance(cov: npt.ArrayLike) -> FloatArray:
    """Return ``cov`` as a symmetric float matrix after checking it is a valid covariance.

    Raises ``NotPositiveSemidefiniteError`` if it is not square, not finite, not symmetric to
    a relative 1e-10, or has an eigenvalue below -1e-10 times the largest. The returned matrix
    is exactly symmetrised, so rounding in the input cannot leak into later steps."""
    m = np.asarray(cov, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] == 0:
        raise NotPositiveSemidefiniteError(
            f"covariance must be square and non-empty, got {m.shape}"
        )
    if not np.isfinite(m).all():
        raise NotPositiveSemidefiniteError("covariance contains NaN or infinite values")
    scale = float(np.abs(m).max())
    if scale == 0.0:
        raise NotPositiveSemidefiniteError("covariance is all zeros")
    if float(np.abs(m - m.T).max()) > SYMMETRY_TOL * scale:
        raise NotPositiveSemidefiniteError("covariance is not symmetric")
    sym: FloatArray = 0.5 * (m + m.T)
    eig = np.linalg.eigvalsh(sym)
    if eig[0] < -PSD_TOL * max(float(eig[-1]), scale):
        raise NotPositiveSemidefiniteError(f"covariance has a negative eigenvalue {eig[0]:.3g}")
    return sym


def cholesky(cov: npt.ArrayLike) -> FloatArray:
    """Lower Cholesky factor of a positive definite covariance; raises
    ``SingularCovarianceError`` if it is only semidefinite (the case to catch before any
    inverse, for example a sample covariance from fewer periods than assets)."""
    m = check_covariance(cov)
    try:
        chol: FloatArray = np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc:
        raise SingularCovarianceError("covariance is not positive definite") from exc
    d = np.diag(chol)
    if float(d.min()) <= 1e-12 * float(d.max()):
        raise SingularCovarianceError("covariance is nearly singular")
    return chol


def solve(cov: npt.ArrayLike, b: npt.ArrayLike) -> FloatArray:
    """Sigma^-1 b by two triangular solves on the Cholesky factor (no explicit inverse)."""
    chol = cholesky(cov)
    y = np.linalg.solve(chol, np.asarray(b, dtype=float))
    out: FloatArray = np.linalg.solve(chol.T, y)
    return out


def sample_cov(returns: npt.ArrayLike) -> FloatArray:
    """Unbiased sample covariance (divisor n - 1), checked PSD."""
    x = check_returns(returns)
    return check_covariance(np.atleast_2d(np.cov(x, rowvar=False, ddof=1)))


def ml_cov(returns: npt.ArrayLike) -> FloatArray:
    """Maximum-likelihood covariance: demeaned, divisor n (the input to the shrinkage)."""
    x = check_returns(returns)
    d = x - x.mean(axis=0)
    return check_covariance(d.T @ d / len(d))


def ewma_cov(returns: npt.ArrayLike, lam: float = EWMA_LAMBDA) -> FloatArray:
    """RiskMetrics covariance around a zero mean: weights proportional to lam^(n-1-t) on row
    t (the last row weighs most), normalised to sum to one so the start-up value does not
    matter."""
    if not 0.0 < lam < 1.0:
        raise InvalidParameterError(f"lam must be in (0, 1), got {lam}")
    x = check_returns(returns)
    w = lam ** np.arange(len(x) - 1, -1, -1, dtype=float)
    w /= w.sum()
    return check_covariance((x * w[:, None]).T @ x)


def _target_scale(s: FloatArray) -> float:
    return float(np.trace(s)) / float(s.shape[0])


def ledoit_wolf(returns: npt.ArrayLike) -> ShrunkCovariance:
    """Ledoit-Wolf (2004) shrinkage of the ML covariance towards trace(S) / p times I.

    With demeaned rows x_t, S = sum x_t x_t' / n, the intensity is min(b2, d2) / d2 where
    d2 = ||S - mu I||^2 / p and b2 = sum_t ||x_t x_t' - S||^2 / (p n^2) (Frobenius norms)."""
    x = check_returns(returns)
    n, p = x.shape
    d = x - x.mean(axis=0)
    s = check_covariance(d.T @ d / n)
    mu = _target_scale(s)
    if p == 1:
        return ShrunkCovariance(s, 0.0)
    d2 = float(np.sum((s - mu * np.eye(p)) ** 2)) / p
    sq = np.sum(d * d, axis=1)
    b2 = (float(np.sum(sq**2)) / n - float(np.sum(s**2))) / (p * n)
    shrink = 0.0 if d2 == 0.0 else min(b2, d2) / d2
    return ShrunkCovariance(_shrink(s, mu, shrink), shrink)


def oas(returns: npt.ArrayLike) -> ShrunkCovariance:
    """Oracle approximating shrinkage towards trace(S) / p times I, as scikit-learn computes
    it: with a = mean(S^2) and mu = trace(S) / p, the intensity is
    min((a + mu^2) / ((n + 1)(a - mu^2 / p)), 1)."""
    x = check_returns(returns)
    n, p = x.shape
    d = x - x.mean(axis=0)
    s = check_covariance(d.T @ d / n)
    mu = _target_scale(s)
    if p == 1:
        return ShrunkCovariance(s, 0.0)
    a = float(np.mean(s**2))
    den = (n + 1) * (a - mu**2 / p)
    shrink = 1.0 if den == 0.0 else min((a + mu**2) / den, 1.0)
    return ShrunkCovariance(_shrink(s, mu, shrink), shrink)


def _shrink(s: FloatArray, mu: float, shrink: float) -> FloatArray:
    out = (1.0 - shrink) * s
    out[np.diag_indices_from(out)] += shrink * mu
    return check_covariance(out)
