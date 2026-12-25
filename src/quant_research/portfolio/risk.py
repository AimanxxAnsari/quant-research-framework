"""Portfolio volatility and risk contributions (Euler allocation).

For weights w and covariance Sigma (per period), sigma_p = sqrt(w' Sigma w). The risk
contribution of asset i is RC_i = w_i (Sigma w)_i / sigma_p, and the contributions add up to
sigma_p exactly (Euler's theorem for a function homogeneous of degree one).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.portfolio.covariance import check_covariance

FloatArray = npt.NDArray[np.float64]


def check_weights(weights: npt.ArrayLike, n: int) -> FloatArray:
    """A finite weight vector of length ``n``."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,):
        raise MisalignedDataError(f"weights must have shape ({n},), got {w.shape}")
    if not np.isfinite(w).all():
        raise InvalidParameterError("weights contain NaN or infinite values")
    return w


def portfolio_vol(weights: npt.ArrayLike, cov: npt.ArrayLike) -> float:
    """sqrt(w' Sigma w), in the covariance's units per period."""
    m = check_covariance(cov)
    w = check_weights(weights, m.shape[0])
    return float(np.sqrt(max(float(w @ m @ w), 0.0)))


def risk_contributions(weights: npt.ArrayLike, cov: npt.ArrayLike) -> FloatArray:
    """RC_i = w_i (Sigma w)_i / sigma_p, summing to sigma_p. Raises if sigma_p is zero."""
    m = check_covariance(cov)
    w = check_weights(weights, m.shape[0])
    vol = float(np.sqrt(max(float(w @ m @ w), 0.0)))
    if vol <= 0.0:
        raise InvalidParameterError("portfolio has zero volatility; contributions undefined")
    out: FloatArray = w * (m @ w) / vol
    return out


def risk_shares(weights: npt.ArrayLike, cov: npt.ArrayLike) -> FloatArray:
    """Risk contributions as fractions of sigma_p (they sum to one)."""
    rc = risk_contributions(weights, cov)
    out: FloatArray = rc / rc.sum()
    return out
