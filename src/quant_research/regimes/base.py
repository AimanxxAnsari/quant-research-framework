"""Shared pieces of the regimes package: its estimation error and input checks.

Inputs are daily log returns as decimals (ADR-0081). Probabilities are stored as natural logs
inside the recursions and turned back into probabilities only at the edges.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MissingValuesError,
    QuantResearchError,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

PROB_TOL = 1e-9  # how far a row of probabilities may sum away from one


class RegimeEstimationError(QuantResearchError):
    """A regime model could not be estimated on the data given (for example a state collapsed
    onto a handful of days, or the likelihood stopped being finite)."""


def check_returns(
    returns: npt.ArrayLike, min_obs: int, what: str = "returns", need_variance: bool = True
) -> FloatArray:
    """Validate daily log returns: one-dimensional, finite, long enough and, when the caller
    estimates something from them (``need_variance``), not constant."""
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 1:
        raise InvalidParameterError(f"{what} must be one-dimensional")
    if x.size == 0:
        raise EmptySeriesError(f"{what} is empty")
    if not np.isfinite(x).all():
        raise MissingValuesError(f"{what} contains NaN or infinite values")
    if x.size < min_obs:
        raise EmptySeriesError(f"{what} has {x.size} observations, need at least {min_obs}")
    if need_variance and np.ptp(x) == 0.0:
        raise InvalidParameterError(f"{what} is constant, so there is no variance to model")
    return x


def check_distribution(p: npt.ArrayLike, what: str) -> FloatArray:
    """A probability vector: finite, non-negative and summing to one."""
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise InvalidParameterError(f"{what} must be a non-empty vector")
    if not np.isfinite(a).all() or np.any(a < 0):
        raise InvalidParameterError(f"{what} must be finite and non-negative")
    if abs(a.sum() - 1.0) > PROB_TOL * a.size:
        raise InvalidParameterError(f"{what} must sum to one, got {a.sum():.12f}")
    return a


def log_safe(p: FloatArray) -> FloatArray:
    """Natural log where log(0) is -inf without a warning (an impossible state, not an error)."""
    with np.errstate(divide="ignore"):
        return np.log(p)
