"""Books: aggregation, equal risk contributions, copula Monte Carlo and stressed correlation.

Units (ADR-0041): positions are fractions of book value; asset returns are daily log returns.
A book's simple return is R = sum_i w_i (exp(r_i) - 1) and its log return is ln(1 + R). Log
returns are never added across assets.

Equal risk contribution (Maillard, Roncalli and Teiletche 2010): weights w > 0 summing to one
with w_i (Sigma w)_i the same for every i. With two assets this is inverse volatility whatever
the correlation; with a diagonal Sigma it is inverse volatility in any dimension.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import (
    AccountWipedOutError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.risk.base import ES_LEVEL, VAR_LEVEL, FloatArray
from quant_research.risk.closed_form import sample_var_es
from quant_research.risk.copula import GaussianCopula, StudentTCopula

Copula = GaussianCopula | StudentTCopula
Quantile = Callable[[FloatArray], FloatArray]  # uniforms -> log returns of one asset


def check_covariance(cov: npt.ArrayLike) -> FloatArray:
    """Symmetric positive definite covariance, or a specific error."""
    s = np.asarray(cov, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        raise MisalignedDataError("covariance must be a square matrix")
    if not np.isfinite(s).all():
        raise MissingValuesError("covariance contains NaN or infinite values")
    if not np.allclose(s, s.T, rtol=1e-10, atol=1e-14):
        raise InvalidParameterError("covariance is not symmetric")
    try:
        np.linalg.cholesky(s)
    except np.linalg.LinAlgError as err:
        raise InvalidParameterError("covariance is not positive definite") from err
    return s


def book_returns(log_returns: npt.ArrayLike, weights: npt.ArrayLike) -> FloatArray:
    """Daily log return of a book holding fractions ``weights`` (fixed, or one row per day)."""
    r = np.asarray(log_returns, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if r.ndim != 2:
        raise MisalignedDataError("log_returns must be (days, assets)")
    if w.shape not in ((r.shape[1],), r.shape):
        raise MisalignedDataError("weights must be (assets,) or (days, assets)")
    if not (np.isfinite(r).all() and np.isfinite(w).all()):
        raise MissingValuesError("returns and weights must be finite")
    simple = (np.expm1(r) * w).sum(axis=1)
    if np.any(simple <= -1.0):
        raise AccountWipedOutError("a day's loss wipes out the book; log return undefined")
    return np.asarray(np.log1p(simple))


def risk_contributions(weights: npt.ArrayLike, cov: npt.ArrayLike) -> FloatArray:
    """Each position's share of portfolio variance, w_i (Sigma w)_i / w' Sigma w (sums to 1)."""
    s = check_covariance(cov)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (s.shape[0],):
        raise MisalignedDataError("one weight per asset is needed")
    total = float(w @ s @ w)
    if total <= 0:
        raise InvalidParameterError("portfolio variance is zero")
    return np.asarray(w * (s @ w) / total)


def equal_risk_weights(
    cov: npt.ArrayLike, tol: float = 1e-12, max_iter: int = 10_000
) -> FloatArray:
    """Long-only equal-risk-contribution weights summing to one (cyclical coordinate descent,
    Griveau-Billion, Richard and Roncalli 2013). Raises if it does not converge."""
    s = check_covariance(cov)
    vol = np.sqrt(np.diag(s))
    x = 1.0 / vol / (1.0 / vol).sum()
    b = 1.0 / s.shape[0]
    for _ in range(max_iter):
        prev = x.copy()
        for i in range(s.shape[0]):
            c = float(s[i] @ x - s[i, i] * x[i])  # covariance with the rest of the book
            x[i] = (-c + np.sqrt(c * c + 4.0 * s[i, i] * b)) / (2.0 * s[i, i])
        if np.max(np.abs(x - prev)) < tol:
            return np.asarray(x / x.sum())
    raise InvalidParameterError(f"equal-risk weights did not converge in {max_iter} sweeps")


# ------------------------------------------------------------------ copula Monte Carlo


@dataclass(frozen=True)
class BookRisk:
    """Monte Carlo book risk: VaR99, VaR97.5 and ES97.5 (positive, book log-return units)
    and the probability that every asset falls below its own 1% quantile on the same day."""

    var99: float
    var975: float
    es975: float
    joint_crash: float


def copula_book_risk(
    copula: Copula,
    marginals: Sequence[Quantile],
    weights: npt.ArrayLike,
    n: int,
    rng: np.random.Generator,
    crash_q: float = 0.01,
) -> BookRisk:
    """Simulate ``n`` days of asset log returns (copula + marginal quantile functions) and
    measure the book's one-day risk."""
    if len(marginals) != copula.dim:
        raise MisalignedDataError("one marginal quantile function per copula dimension")
    if n < 10_000:
        raise InvalidParameterError("use at least 10,000 simulations for 1% tails")
    u = copula.sample(n, rng)
    r = np.column_stack([q(u[:, i]) for i, q in enumerate(marginals)])
    book = book_returns(r, weights)
    v99, _ = sample_var_es(book, VAR_LEVEL)
    v975, e975 = sample_var_es(book, ES_LEVEL)
    crash = float(np.mean(np.all(u < crash_q, axis=1)))
    return BookRisk(v99, v975, e975, crash)


# ------------------------------------------------------------------ stressed correlation


def split_correlation(
    returns: npt.ArrayLike, stressed: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Correlation matrices on calm days and on stressed days (a boolean mask per day)."""
    r = np.asarray(returns, dtype=np.float64)
    m = np.asarray(stressed, dtype=bool)
    if r.ndim != 2 or m.shape != (r.shape[0],):
        raise MisalignedDataError("returns must be (days, assets) and the mask one per day")
    if min(m.sum(), (~m).sum()) < 30:
        raise InvalidParameterError("need at least 30 calm and 30 stressed days")
    return np.corrcoef(r[~m], rowvar=False), np.corrcoef(r[m], rowvar=False)


def exceedance_correlation(x: npt.ArrayLike, y: npt.ArrayLike, q: float) -> float:
    """Longin and Solnik (2001): correlation of x and y on days when both are below their own
    q-quantile (q < 0.5) or both above it (q > 0.5)."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise MisalignedDataError("x and y must be one-dimensional and the same length")
    if not 0.0 < q < 1.0 or q == 0.5:
        raise InvalidParameterError("q must be in (0, 1) and not 0.5")
    qa, qb = np.quantile(a, q), np.quantile(b, q)
    m = (a < qa) & (b < qb) if q < 0.5 else (a > qa) & (b > qb)
    if m.sum() < 30:
        raise InvalidParameterError(f"only {int(m.sum())} joint exceedances; need 30")
    return float(np.corrcoef(a[m], b[m])[0, 1])
