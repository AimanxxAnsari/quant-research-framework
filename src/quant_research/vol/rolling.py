"""Out-of-sample forecasts: refit on a schedule, forecast every day with frozen parameters.

At each refit origin t_k the model is fitted on returns up to and including t_k (all of them,
or the last ``window``). Its parameters are then frozen and used for every origin from t_k up
to the day before the next refit. A forecast made at origin o covers days o+1 .. o+h. The
refit every 21 days follows common practice (Hansen and Lunde 2005 refit less often still);
refitting daily costs 21 times as much and barely moves GARCH parameters.

If a refit fails (the optimiser does not converge), the previous parameters are kept for that
block, a warning is logged and the refit table marks the failure. If the very first refit
fails, that block has no forecasts (NaN) and the table says so.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.vol.base import (
    FittedVolatility,
    VolatilityEstimationError,
    VolatilityModel,
    check_horizons,
    check_returns,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RollingSpec:
    """Schedule for out-of-sample forecasts. ``window=None`` means an expanding window."""

    horizons: tuple[int, ...] = (1, 5, 22)
    min_train: int = 1000
    refit_every: int = 21
    window: int | None = None

    def __post_init__(self) -> None:
        check_horizons(self.horizons)
        if self.min_train < 1:
            raise InvalidParameterError("min_train must be positive")
        if self.refit_every < 1:
            raise InvalidParameterError("refit_every must be positive")
        if self.window is not None and self.window < self.min_train:
            raise InvalidParameterError("window must be at least min_train")


@dataclass(frozen=True)
class RollingForecasts:
    """``variance``: rows are origin dates, columns horizons (sum of daily variances).
    ``refits``: one row per refit date with the parameters used and whether the fit failed."""

    model: str
    variance: pd.DataFrame
    refits: pd.DataFrame

    @property
    def failed_refits(self) -> int:
        return int(self.refits["failed"].sum())


def _check_series(returns: pd.Series) -> None:
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise MisalignedDataError("returns need a DatetimeIndex")
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise MisalignedDataError("returns dates must be strictly increasing")


def rolling_forecasts(
    model: VolatilityModel, returns: pd.Series, spec: RollingSpec | None = None
) -> RollingForecasts:
    """Out-of-sample cumulative variance forecasts from every origin after ``min_train``."""
    spec = spec or RollingSpec()
    _check_series(returns)
    x = check_returns(returns.to_numpy(dtype=np.float64), max(spec.min_train, model.min_obs))
    out = np.full((x.size, len(spec.horizons)), np.nan)
    fitted: FittedVolatility | None = None
    rows: list[dict[str, object]] = []
    for t in range(spec.min_train - 1, x.size, spec.refit_every):
        lo = 0 if spec.window is None else max(0, t + 1 - spec.window)
        failed = False
        try:
            fitted = model.fit(x[lo : t + 1])
        except VolatilityEstimationError as err:
            failed = True
            log.warning("%s: refit at %s failed, keeping previous parameters: %s",
                        model.name, returns.index[t].date(), err)  # fmt: skip
        rows.append({"date": returns.index[t], "failed": failed,
                     **(dict(fitted.params) if fitted else {})})  # fmt: skip
        if fitted is None:
            continue
        end = min(t + spec.refit_every, x.size)  # block of origins t .. end - 1
        # the fitted model reads data from its own window start, never past the block's end
        out[t:end] = fitted.forecast(x[lo:end], t - lo, spec.horizons)
    variance = pd.DataFrame(out, index=returns.index, columns=list(spec.horizons))
    variance = variance.iloc[spec.min_train - 1 :]
    variance.index.name = "origin"
    return RollingForecasts(model.name, variance, pd.DataFrame(rows).set_index("date"))
