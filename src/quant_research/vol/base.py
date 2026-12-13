"""The volatility-model interface shared by every model and by later pillars (risk engine).

A model is fitted once on a training sample and then used, with its parameters frozen, to
forecast from many origins. The contract that keeps forecasts honest:

    FittedVolatility.forecast(returns, start, horizons)[i, j]
        = expected sum of squared daily log returns over days o+1 .. o+h_j,
          where o = start + i, using returns[: o + 1] only.

So row i may read the returns up to and including its origin, never after it. A shared test
truncates the input after each origin and checks every model gives the same row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MissingValuesError,
    QuantResearchError,
)

FloatArray = npt.NDArray[np.float64]


class VolatilityEstimationError(QuantResearchError):
    """A model could not be estimated on the data given (for example the optimiser failed)."""


class FittedVolatility(Protocol):
    """A model with its parameters fixed, ready to forecast."""

    @property
    def params(self) -> Mapping[str, float]:
        """Estimated parameters in the model's own units (documented by each model)."""
        ...

    def forecast(self, returns: FloatArray, start: int, horizons: Sequence[int]) -> FloatArray:
        """Cumulative variance forecasts, shape (len(returns) - start, len(horizons))."""
        ...


class VolatilityModel(Protocol):
    """Something that can be fitted to daily log returns."""

    @property
    def name(self) -> str:
        """Short label used in tables and charts."""
        ...

    @property
    def min_obs(self) -> int:
        """Fewest training returns the model accepts."""
        ...

    def fit(self, returns: FloatArray) -> FittedVolatility:
        """Estimate the parameters; raises VolatilityEstimationError if that fails."""
        ...


def check_returns(returns: npt.ArrayLike, min_obs: int, what: str = "returns") -> FloatArray:
    """Validate daily log returns: one-dimensional, finite, long enough, not all zero."""
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 1:
        raise InvalidParameterError(f"{what} must be one-dimensional")
    if x.size == 0:
        raise EmptySeriesError(f"{what} is empty")
    if not np.isfinite(x).all():
        raise MissingValuesError(f"{what} contains NaN or infinite values")
    if x.size < min_obs:
        raise EmptySeriesError(f"{what} has {x.size} observations, need at least {min_obs}")
    if not np.any(x):
        raise InvalidParameterError(f"{what} is all zeros, so there is no variance to model")
    return x


def check_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    """Horizons must be distinct positive integers, in increasing order."""
    h = tuple(int(v) for v in horizons)
    if not h:
        raise InvalidParameterError("need at least one horizon")
    if any(v < 1 for v in h):
        raise InvalidParameterError(f"horizons must be positive, got {h}")
    if list(h) != sorted(set(h)):
        raise InvalidParameterError(f"horizons must be distinct and increasing, got {h}")
    return h


def check_start(returns: FloatArray, start: int) -> None:
    """The first origin has to fall inside the series."""
    if not 0 <= start < returns.size:
        raise InvalidParameterError(f"start must be in [0, {returns.size - 1}], got {start}")


def cumulate(daily: FloatArray, horizons: tuple[int, ...]) -> FloatArray:
    """Turn per-day variance paths (origins x max horizon) into sums over each horizon."""
    total = np.cumsum(daily, axis=1)
    return total[:, [h - 1 for h in horizons]]
