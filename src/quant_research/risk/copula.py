"""d-dimensional Gaussian and Student-t copulas for joint crashes (extends ``pairs/copula.py``).

For a correlation matrix R and uniforms u in (0, 1)^d, with x_i = F^{-1}(u_i):

    Gaussian   log c(u) = -1/2 ln|R| - 1/2 x'(R^{-1} - I) x,           x_i = Phi^{-1}(u_i)
    Student-t  log c(u) = log f_{nu,R}(x) - sum_i log f_nu(x_i),         x_i = t_nu^{-1}(u_i)

where f_{nu,R} is the multivariate t density with unit scale matrix R. The t copula has tail
dependence lambda = 2 t_{nu+1}(-sqrt((nu + 1)(1 - rho) / (1 + rho))) for every pair; the
Gaussian has none, so for the same correlation it gives fewer joint crashes.

Fitting is semi-parametric: margins by pseudo-observations (ranks / (n + 1)), the Gaussian R
from the correlation of normal scores, the t R from Kendall's tau (rho = sin(pi tau / 2), the
Lindskog, McNeil and Schmock 2003 estimator) and nu by profile maximum likelihood. A tau
matrix that is not positive definite is repaired by clipping eigenvalues, with a warning.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy import optimize, special, stats

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.risk.base import FloatArray

log = logging.getLogger(__name__)

EIG_FLOOR = 1e-6  # smallest eigenvalue kept when repairing a correlation matrix
NU_BOUNDS = (2.05, 200.0)
CLIP = 1e-12  # keeps uniforms strictly inside (0, 1) after float rounding


def check_correlation(corr: npt.ArrayLike, tol: float = 1e-10) -> FloatArray:
    """A symmetric, positive definite matrix with a unit diagonal, or a specific error."""
    r = np.asarray(corr, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != r.shape[1] or r.shape[0] < 2:
        raise MisalignedDataError("correlation must be a square matrix of size at least 2")
    if not np.isfinite(r).all():
        raise MissingValuesError("correlation contains NaN or infinite values")
    if not np.allclose(r, r.T, atol=tol):
        raise InvalidParameterError("correlation matrix is not symmetric")
    if not np.allclose(np.diag(r), 1.0, atol=tol):
        raise InvalidParameterError("correlation matrix needs ones on the diagonal")
    try:
        np.linalg.cholesky(r)
    except np.linalg.LinAlgError as err:
        raise InvalidParameterError("correlation matrix is not positive definite") from err
    return r


def nearest_correlation(r: npt.ArrayLike) -> tuple[FloatArray, bool]:
    """Clip eigenvalues at ``EIG_FLOOR`` and rescale to a unit diagonal. Returns the matrix
    and whether it had to change."""
    a = np.asarray(r, dtype=np.float64)
    a = (a + a.T) / 2.0
    vals, vecs = np.linalg.eigh(a)
    if vals.min() >= EIG_FLOOR:
        return a, False
    fixed = (vecs * np.maximum(vals, EIG_FLOOR)) @ vecs.T
    d = np.sqrt(np.diag(fixed))
    out = fixed / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out, True


def _check_u(u: npt.ArrayLike, d: int) -> FloatArray:
    x = np.atleast_2d(np.asarray(u, dtype=np.float64))
    if x.shape[1] != d:
        raise MisalignedDataError(f"uniforms need {d} columns, got {x.shape[1]}")
    if not np.all((x > 0) & (x < 1)):
        raise InvalidParameterError("uniforms must lie strictly inside (0, 1)")
    return x


@dataclass(frozen=True)
class GaussianCopula:
    """Gaussian copula with correlation matrix ``corr``."""

    corr: FloatArray
    _chol: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        r = check_correlation(self.corr)
        object.__setattr__(self, "corr", r)
        object.__setattr__(self, "_chol", np.linalg.cholesky(r))

    @property
    def dim(self) -> int:
        return int(self.corr.shape[0])

    def logpdf(self, u: npt.ArrayLike) -> FloatArray:
        x = special.ndtri(_check_u(u, self.dim))
        z = np.linalg.solve(self._chol, x.T)  # L^{-1} x, so z'z = x' R^{-1} x
        logdet = 2.0 * np.log(np.diag(self._chol)).sum()
        return np.asarray(-0.5 * logdet - 0.5 * ((z * z).sum(axis=0) - (x * x).sum(axis=1)))

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        x = rng.standard_normal((n, self.dim)) @ self._chol.T
        return np.asarray(np.clip(special.ndtr(x), CLIP, 1.0 - CLIP))


@dataclass(frozen=True)
class StudentTCopula:
    """Student-t copula with correlation ``corr`` and ``nu`` degrees of freedom."""

    corr: FloatArray
    nu: float
    _chol: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        r = check_correlation(self.corr)
        if not (math.isfinite(self.nu) and self.nu > 0):
            raise InvalidParameterError("nu must be positive and finite")
        object.__setattr__(self, "corr", r)
        object.__setattr__(self, "_chol", np.linalg.cholesky(r))

    @property
    def dim(self) -> int:
        return int(self.corr.shape[0])

    def logpdf(self, u: npt.ArrayLike) -> FloatArray:
        d, nu = self.dim, self.nu
        x = stats.t.ppf(_check_u(u, d), nu)
        z = np.linalg.solve(self._chol, x.T)
        q = (z * z).sum(axis=0)
        logdet = 2.0 * np.log(np.diag(self._chol)).sum()
        joint = (special.gammaln((nu + d) / 2) - special.gammaln(nu / 2)
                 - d / 2 * math.log(nu * math.pi) - 0.5 * logdet
                 - (nu + d) / 2 * np.log1p(q / nu))  # fmt: skip
        return np.asarray(joint - stats.t.logpdf(x, nu).sum(axis=1))

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        x = rng.standard_normal((n, self.dim)) @ self._chol.T
        w = np.sqrt(rng.chisquare(self.nu, n) / self.nu)
        return np.asarray(np.clip(stats.t.cdf(x / w[:, None], self.nu), CLIP, 1.0 - CLIP))

    def tail_dependence(self) -> FloatArray:
        """Pairwise lower (= upper) tail dependence coefficients."""
        r = np.clip(self.corr, -1.0 + 1e-15, 1.0 - 1e-15)
        arg = -np.sqrt((self.nu + 1.0) * (1.0 - r) / (1.0 + r))
        return np.asarray(2.0 * stats.t.cdf(arg, self.nu + 1.0))


def pseudo_observations(data: npt.ArrayLike) -> FloatArray:
    """Column-wise ranks / (n + 1)."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 30 or x.shape[1] < 2:
        raise MisalignedDataError("need a (days, series) array with 30+ days and 2+ series")
    if not np.isfinite(x).all():
        raise MissingValuesError("data contain NaN or infinite values")
    return np.asarray(stats.rankdata(x, axis=0) / (x.shape[0] + 1))


def fit_gaussian_copula(data: npt.ArrayLike) -> GaussianCopula:
    """Correlation of the normal scores of the pseudo-observations."""
    z = special.ndtri(pseudo_observations(data))
    r, changed = nearest_correlation(np.corrcoef(z, rowvar=False))
    if changed:
        log.warning("normal-score correlation was not positive definite; eigenvalues clipped")
    return GaussianCopula(r)


def kendall_correlation(data: npt.ArrayLike) -> tuple[FloatArray, bool]:
    """rho_ij = sin(pi tau_ij / 2) from pairwise Kendall's tau, repaired if needed."""
    x = np.asarray(data, dtype=np.float64)
    d = x.shape[1]
    r = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            tau = float(stats.kendalltau(x[:, i], x[:, j]).statistic)
            r[i, j] = r[j, i] = math.sin(math.pi * tau / 2.0)
    return nearest_correlation(r)


def fit_t_copula(data: npt.ArrayLike) -> StudentTCopula:
    """Kendall's tau for the correlation, profile likelihood for nu."""
    u = pseudo_observations(data)
    r, changed = kendall_correlation(data)
    if changed:
        log.warning("Kendall-tau correlation was not positive definite; eigenvalues clipped")

    def nll(log_nu: float) -> float:
        return -float(StudentTCopula(r, math.exp(log_nu)).logpdf(u).sum())

    lo, hi = (math.log(b) for b in NU_BOUNDS)
    res = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded")
    return StudentTCopula(r, math.exp(float(res.x)))


def joint_crash_probability(
    copula: GaussianCopula | StudentTCopula, q: float, rng: np.random.Generator
) -> float:
    """P(U_i < q for every i): the chance that all assets fall below their own q-quantile on
    the same day, from the multivariate normal or t CDF (Genz's algorithm, which is itself a
    quasi Monte Carlo integral; ``rng`` fixes it, error around 1e-3 relative)."""
    if not 0.0 < q < 0.5:
        raise InvalidParameterError("q must be in (0, 0.5)")
    d = copula.dim
    if isinstance(copula, GaussianCopula):
        x = np.full(d, float(special.ndtri(q)))
        return float(stats.multivariate_normal(cov=copula.corr).cdf(x, rng=rng))
    x = np.full(d, float(stats.t.ppf(q, copula.nu)))
    # the scipy stubs only allow an integer df, but scipy itself takes any positive df
    mvt = cast(Any, stats.multivariate_t)(shape=copula.corr, df=copula.nu)
    return float(mvt.cdf(x, maxpts=2_000_000, random_state=rng))
