"""HAR model on daily squared returns, one direct regression per horizon (ADR-0060).

Corsi's (2009) HAR-RV uses intraday realised variance. We have daily closes only, so the daily
"realised variance" is the squared return r2_t, a noisy but unbiased proxy. For origin o and
horizon h:

    sum_{k=1..h} r2_{o+k} = b0 + b_d r2_o + b_w mean(r2_{o-4..o}) + b_m mean(r2_{o-21..o}) + e

fitted by OLS. Forecasting the h-day sum directly avoids iterating a daily model. The 22-day
target averages away most of the noise in r2; the 1-day target does not, which is why the
study reports the horizons separately.

OLS can give a negative forecast after a long calm spell if the intercept is negative. Those
forecasts are floored at ``floor_frac`` times h times the training mean of r2, and a warning
says how many were floored, so the fix is visible rather than silent.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from quant_research.errors import InvalidParameterError
from quant_research.vol.base import (
    FloatArray,
    VolatilityEstimationError,
    check_horizons,
    check_returns,
    check_start,
)

log = logging.getLogger(__name__)

LAGS = (1, 5, 22)  # day, week, month (Corsi 2009)
MIN_ROWS = 250  # regression rows needed for the longest horizon


def har_features(returns: FloatArray) -> FloatArray:
    """Rows [1, r2_o, weekly mean, monthly mean] for each origin o; NaN before day 21."""
    r2 = returns**2
    out = np.full((returns.size, 4), np.nan)
    first = LAGS[-1] - 1
    out[first:, 0] = 1.0
    for j, lag in enumerate(LAGS, start=1):
        means = np.convolve(r2, np.full(lag, 1.0 / lag), mode="valid")  # means[i] ends at i+lag-1
        out[first:, j] = means[first - lag + 1 :]
    return out


@dataclass(frozen=True)
class Har:
    """Direct multi-horizon HAR. Forecasts are only available for the horizons it was fitted on."""

    horizons: tuple[int, ...] = (1, 5, 22)
    floor_frac: float = 0.01

    def __post_init__(self) -> None:
        check_horizons(self.horizons)
        if not 0.0 < self.floor_frac < 1.0:
            raise InvalidParameterError("floor_frac must be in (0, 1)")

    @property
    def name(self) -> str:
        return "HAR"

    @property
    def min_obs(self) -> int:
        return LAGS[-1] + self.horizons[-1] + MIN_ROWS

    def fit(self, returns: FloatArray) -> FittedHar:
        """One OLS per horizon on every origin whose h-day target lies inside the sample."""
        x = check_returns(returns, self.min_obs)
        feats = har_features(x)
        csum = np.concatenate([[0.0], np.cumsum(x**2)])
        coefs = np.empty((len(self.horizons), 4))
        for i, h in enumerate(self.horizons):
            origins = np.arange(LAGS[-1] - 1, x.size - h)
            target = csum[origins + h + 1] - csum[origins + 1]
            beta, _, rank, _ = np.linalg.lstsq(feats[origins], target, rcond=None)
            if rank < 4:
                raise VolatilityEstimationError(f"HAR design is rank deficient at horizon {h}")
            coefs[i] = beta
        return FittedHar(self, coefs, float(np.mean(x**2)))


@dataclass(frozen=True)
class FittedHar:
    """Coefficients per horizon, columns [const, day, week, month]."""

    model: Har
    coefs: FloatArray
    train_mean_r2: float

    @property
    def params(self) -> Mapping[str, float]:
        out: dict[str, float] = {}
        for h, row in zip(self.model.horizons, self.coefs, strict=True):
            for label, v in zip(("const", "day", "week", "month"), row, strict=True):
                out[f"h{h}_{label}"] = float(v)
        return out

    def forecast(self, returns: FloatArray, start: int, horizons: Sequence[int]) -> FloatArray:
        x = check_returns(returns, LAGS[-1])
        check_start(x, start)
        hs = check_horizons(horizons)
        missing = set(hs) - set(self.model.horizons)
        if missing:
            raise InvalidParameterError(f"HAR was not fitted for horizons {sorted(missing)}")
        if start < LAGS[-1] - 1:
            raise InvalidParameterError(f"first origin must be at least {LAGS[-1] - 1}")
        feats = har_features(x)[start:]
        rows = [self.model.horizons.index(h) for h in hs]
        out = feats @ self.coefs[rows].T
        floor = self.model.floor_frac * self.train_mean_r2 * np.asarray(hs, dtype=np.float64)
        low = out < floor
        if low.any():
            log.warning("HAR: %d of %d forecasts were below the floor and set to it",
                        int(low.sum()), low.size)  # fmt: skip
            out = np.where(low, floor, out)
        return out
