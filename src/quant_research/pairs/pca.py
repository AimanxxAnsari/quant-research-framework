"""PCA statistical arbitrage: stock residuals (Avellaneda and Lee 2010) and curve butterflies.

Stocks. On a window of daily returns, take the top k eigenvectors v_j of the correlation matrix.
The eigenportfolio j holds v_ij / sigma_i of stock i, so its return is F_j = sum_i v_ij R_i /
sigma_i. Each stock's returns are regressed on the F_j with an intercept; the residuals are the
idiosyncratic returns, and their running sum X is modelled as OU. The s-score is
(X_t - m) / sigma_eq from that fit (see ``ou.py``); with an intercept the residuals sum to zero,
so X ends at zero and s = -m / sigma_eq, as in the paper. Stocks whose fitted half-life exceeds
``max_half_life`` get no score (the paper keeps a mean-reversion time under half the window).

Curve. On a window of daily yield changes (same units, so the covariance matrix), the top k
eigenvectors W are level, slope and curvature. A yield curve y is split into the part those
factors explain and a residual r = (I - W W') (y - mean): the residual is what a butterfly
trades. A butterfly on tenors (a, b, c) holds one unit of the belly b and wing amounts chosen so
the position has no exposure to the first two factors.

Units: returns in log points per day; yields and residuals in the curve's own units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.pairs.screen import _check_levels

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PCAFit:
    """Top-k eigenvalues (largest first), eigenvectors as columns (each with a positive sum, so
    the first one reads as a level or market factor) and the share of variance explained."""

    eigenvalues: FloatArray
    vectors: FloatArray
    explained: FloatArray


def _check_matrix(a: npt.ArrayLike, k: int, name: str) -> FloatArray:
    x = _check_levels(a, name)
    if x.ndim != 2:
        raise MisalignedDataError(f"{name} must be a 2-d array (days, series)")
    if not 1 <= k < x.shape[1]:
        raise InvalidParameterError(f"k must be in [1, {x.shape[1]})")
    return x


def pca(data: npt.ArrayLike, k: int, correlation: bool) -> PCAFit:
    """Principal components of the columns of ``data`` (days, series)."""
    x = _check_matrix(data, k, "data")
    m = np.corrcoef(x, rowvar=False) if correlation else np.cov(x, rowvar=False)
    vals, vecs = np.linalg.eigh(m)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    vecs = vecs * np.where(vecs.sum(axis=0) < 0, -1.0, 1.0)
    return PCAFit(vals[:k], vecs[:, :k], vals[:k] / vals.sum())


# ------------------------------------------------------------------ stocks


@dataclass(frozen=True)
class Residuals:
    """Factor returns (days, k), betas (series, k), intercepts and residual returns."""

    factor_returns: FloatArray
    betas: FloatArray
    intercepts: FloatArray
    residuals: FloatArray


def factor_residuals(returns: npt.ArrayLike, k: int) -> Residuals:
    """Eigenportfolio returns from the correlation PCA of ``returns`` and each series'
    residual from an OLS on them (with an intercept), all on the same window."""
    r = _check_matrix(returns, k, "returns")
    fit = pca(r, k, correlation=True)
    sd = r.std(axis=0, ddof=1)
    f = r @ (fit.vectors / sd[:, None])
    X = np.column_stack([np.ones(len(r)), f])
    coef, *_ = np.linalg.lstsq(X, r, rcond=None)
    return Residuals(f, coef[1:].T, coef[0], r - X @ coef)


def _ar1_columns(
    x: FloatArray, bias_correct: bool = False
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Column-wise AR(1) by OLS: phi, mean and equilibrium sd (inf / NaN without reversion).
    ``bias_correct`` adds Kendall's (1 + 3 phi) / n, as in ``ou.fit_ou``."""
    lag, cur = x[:-1], x[1:]
    lm, cm = lag.mean(axis=0), cur.mean(axis=0)
    dl = lag - lm
    phi = np.sum(dl * (cur - cm), axis=0) / np.sum(dl * dl, axis=0)
    if bias_correct:
        phi = np.minimum(phi + (1.0 + 3.0 * phi) / len(cur), 1.0 - 1e-6)
    c = cm - phi * lm
    resid = cur - c - phi * lag
    sigma = resid.std(axis=0, ddof=2)
    ok = (phi > 0) & (phi < 1)
    safe = np.where(ok, phi, 0.5)
    mean = np.where(ok, c / (1.0 - safe), np.nan)
    sig_eq = np.where(ok, sigma / np.sqrt(1.0 - safe**2), np.inf)
    return phi, mean, sig_eq


def pca_s_scores(
    returns: npt.ArrayLike,
    k: int,
    pca_window: int = 252,
    ou_window: int = 60,
    max_half_life: float = 30.0,
    bias_correct: bool = False,
) -> FloatArray:
    """s-score of every series on every day from data up to that day (NaN until a full PCA
    window, and where the residual is not mean-reverting fast enough). The position a score
    triggers applies from the next day.

    On a 60-day window the OLS AR(1) makes random walks look mean-reverting, so the half-life
    filter lets many of them through; ``bias_correct`` applies Kendall's correction first."""
    r = _check_matrix(returns, k, "returns")
    if not 30 <= ou_window <= pca_window <= len(r):
        raise InvalidParameterError("need 30 <= ou_window <= pca_window <= number of days")
    if not max_half_life > 0:
        raise InvalidParameterError("max_half_life must be positive")
    phi_min = 0.5 ** (1.0 / max_half_life)
    out = np.full(r.shape, np.nan)
    for t in range(pca_window - 1, len(r)):
        res = factor_residuals(r[t - pca_window + 1 : t + 1], k).residuals[-ou_window:]
        level = np.cumsum(res, axis=0)
        phi, mean, sig_eq = _ar1_columns(level, bias_correct)
        drop = (phi >= phi_min) | (phi <= 0)  # too slow, or no reversion
        s = (level[-1] - mean) / sig_eq
        out[t] = np.where(drop | ~np.isfinite(s), np.nan, s)
    return out


# ------------------------------------------------------------------ curve


@dataclass(frozen=True)
class CurvePCA:
    """Loadings W (tenors, k) from yield changes and the mean curve used to centre levels."""

    loadings: FloatArray
    mean: FloatArray
    explained: FloatArray


def fit_curve_pca(yields: npt.ArrayLike, k: int = 3) -> CurvePCA:
    """PCA of daily yield changes (covariance), with the window's mean curve."""
    y = _check_matrix(yields, k, "yields")
    fit = pca(np.diff(y, axis=0), k, correlation=False)
    return CurvePCA(fit.vectors, y.mean(axis=0), fit.explained)


def curve_residuals(yields: npt.ArrayLike, fit: CurvePCA) -> FloatArray:
    """Residual of each curve after removing the k factors: (I - W W') (y - mean)."""
    y = _check_levels(yields, "yields")
    if y.ndim != 2 or y.shape[1] != fit.loadings.shape[0]:
        raise MisalignedDataError("yields must have one column per tenor of the fit")
    d = y - fit.mean
    return np.asarray(d - (d @ fit.loadings) @ fit.loadings.T, dtype=float)


def butterfly_weights(loadings: npt.ArrayLike, wings: tuple[int, int], belly: int) -> FloatArray:
    """Weights on every tenor (zero off the three used): +1 on the belly and wing amounts that
    cancel the exposure to the first two factors. Yield-space weights; turning them into
    positions in bonds needs each tenor's duration."""
    w = np.asarray(loadings, dtype=float)
    if w.ndim != 2 or w.shape[1] < 2:
        raise MisalignedDataError("loadings must be (tenors, k) with k >= 2")
    a, c = wings
    if len({a, belly, c}) != 3 or not all(0 <= i < w.shape[0] for i in (a, belly, c)):
        raise InvalidParameterError("wings and belly must be three different tenor indices")
    m = w[[a, c], :2].T  # 2 x 2: factor exposure of each wing
    if abs(np.linalg.det(m)) < 1e-12:
        raise InvalidParameterError("the wings cannot hedge the first two factors")
    wing = np.linalg.solve(m, -w[belly, :2])
    out = np.zeros(w.shape[0])
    out[[a, c]], out[belly] = wing, 1.0
    if not math.isclose(float(np.abs(out @ w[:, :2]).max()), 0.0, abs_tol=1e-9):
        raise InvalidParameterError("hedge failed: exposure left on the first two factors")
    return out
