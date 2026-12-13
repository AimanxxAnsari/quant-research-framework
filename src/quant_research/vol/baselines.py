"""The two baselines every model has to beat: RiskMetrics EWMA and a 21-day rolling mean.

Both assume a zero mean, like the GARCH models, and both give a flat term structure: the
h-day forecast is h times the next-day forecast. Neither has parameters to estimate, so
``fit`` only checks the data.

    EWMA     f_o = lam f_{o-1} + (1 - lam) r2_o,  f at the first full window = sample variance
    Rolling  f_o = mean(r2_{o-w+1} .. r2_o)

f_o is the forecast for day o+1 made at the close of day o.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from quant_research.errors import InvalidParameterError
from quant_research.vol.base import FloatArray, check_horizons, check_returns, check_start


def _flat(next_day: FloatArray, start: int, horizons: Sequence[int], first: int) -> FloatArray:
    if start < first:
        raise InvalidParameterError(f"first origin must be at least {first}, got {start}")
    hs = np.asarray(check_horizons(horizons), dtype=np.float64)
    return next_day[start:, None] * hs[None, :]


@dataclass(frozen=True)
class Ewma:
    """RiskMetrics EWMA (ADR-0005: lambda 0.94, started from the first 21 returns)."""

    lam: float = 0.94
    init_window: int = 21

    def __post_init__(self) -> None:
        if not 0.0 < self.lam < 1.0:
            raise InvalidParameterError(f"lam must be in (0, 1), got {self.lam}")
        if self.init_window < 2:
            raise InvalidParameterError("init_window must be at least 2")

    @property
    def name(self) -> str:
        return "EWMA"

    @property
    def min_obs(self) -> int:
        return self.init_window

    def fit(self, returns: FloatArray) -> FittedEwma:
        check_returns(returns, self.min_obs)
        return FittedEwma(self)


@dataclass(frozen=True)
class FittedEwma:
    model: Ewma

    @property
    def params(self) -> Mapping[str, float]:
        return {"lambda": self.model.lam}

    def forecast(self, returns: FloatArray, start: int, horizons: Sequence[int]) -> FloatArray:
        x = check_returns(returns, self.model.init_window)
        check_start(x, start)
        lam, w = self.model.lam, self.model.init_window
        f = np.full(x.size, np.nan)
        f[w - 1] = np.var(x[:w], ddof=1)
        if x.size > w:
            # f_o = lam f_{o-1} + (1 - lam) r2_o, run as a linear filter
            f[w:] = lfilter([1.0 - lam], [1.0, -lam], x[w:] ** 2, zi=[lam * f[w - 1]])[0]
        return _flat(f, start, horizons, w - 1)


@dataclass(frozen=True)
class RollingMean:
    """Mean of the last ``window`` squared returns (ADR-0005: one month, 21 days)."""

    window: int = 21

    def __post_init__(self) -> None:
        if self.window < 2:
            raise InvalidParameterError("window must be at least 2")

    @property
    def name(self) -> str:
        return f"Roll{self.window}"

    @property
    def min_obs(self) -> int:
        return self.window

    def fit(self, returns: FloatArray) -> FittedRollingMean:
        check_returns(returns, self.min_obs)
        return FittedRollingMean(self)


@dataclass(frozen=True)
class FittedRollingMean:
    model: RollingMean

    @property
    def params(self) -> Mapping[str, float]:
        return {"window": float(self.model.window)}

    def forecast(self, returns: FloatArray, start: int, horizons: Sequence[int]) -> FloatArray:
        w = self.model.window
        x = check_returns(returns, w)
        check_start(x, start)
        f = np.full(x.size, np.nan)
        f[w - 1 :] = np.convolve(x**2, np.full(w, 1.0 / w), mode="valid")
        return _flat(f, start, horizons, w - 1)
