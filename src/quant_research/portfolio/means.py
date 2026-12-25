"""Expected-return estimates for mean-variance: the sample mean and the Bayes-Stein mean.

Bayes-Stein (Jorion 1986, Journal of Financial and Quantitative Analysis) shrinks every
sample mean towards the mean return of the sample minimum-variance portfolio::

    mu_bs = (1 - phi) mu_hat + phi mu_0 1,      mu_0 = 1' S^-1 mu_hat / 1' S^-1 1
    phi = (N + 2) / ((N + 2) + T (mu_hat - mu_0 1)' S^-1 (mu_hat - mu_0 1))

with S = (T - 1) / (T - N - 2) times the sample covariance, so it needs T > N + 2. Units are
those of the returns (simple returns per period).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import EmptySeriesError
from quant_research.portfolio.covariance import check_returns, sample_cov, solve

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ShrunkMean:
    """Shrunk means, the shrinkage weight phi in [0, 1] and the target mu_0."""

    mean: FloatArray
    shrinkage: float
    target: float


def sample_mean(returns: npt.ArrayLike) -> FloatArray:
    """Column means of a (periods, assets) array."""
    out: FloatArray = check_returns(returns).mean(axis=0)
    return out


def bayes_stein_mean(returns: npt.ArrayLike) -> ShrunkMean:
    """Jorion's Bayes-Stein mean (see the module docstring)."""
    x = check_returns(returns)
    t, n = x.shape
    if t <= n + 2:
        raise EmptySeriesError(f"Bayes-Stein needs more than N + 2 = {n + 2} periods, got {t}")
    s = sample_cov(x) * (t - 1) / (t - n - 2)
    mu = x.mean(axis=0)
    ones = np.ones(n)
    s_inv_1 = solve(s, ones)
    mu0 = float(s_inv_1 @ mu) / float(s_inv_1.sum())
    gap = mu - mu0
    quad = float(gap @ solve(s, gap))
    phi = (n + 2) / ((n + 2) + t * quad)
    return ShrunkMean((1.0 - phi) * mu + phi * mu0, float(phi), mu0)
