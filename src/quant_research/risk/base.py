"""The risk-measure interface and the conventions every Pillar 9 module shares (ADR-0041).

Conventions, in one place:

- Inputs are daily log returns as decimals (the ``vol`` convention, ADR-0061), zero mean.
- VaR and ES are positive numbers in the same units: a loss threshold. A VaR breach on day t
  means ``returns[t] < -var[t]``, as in ``risk/var.py`` (Pillar 5).
- Levels are confidence levels: ``level=0.99`` is the 99% VaR, whose breach probability is 1%.
  Every measure reports VaR at 99% (the backtesting level) and VaR and ES at 97.5% (the FRTB
  level). ES needs VaR at its own level for the Acerbi-Szekely and FZ0 tests, so both come
  together.
- A forecast for target day t uses ``returns[:t]`` only. ``forecast(returns, start)`` gives one
  row per target day ``start .. len(returns) - 1``.
- Model refits follow the Pillar 11 schedule: refit every 21 days on an expanding window,
  parameters frozen in between, a failed refit keeps the previous parameters with a warning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt

from quant_research.errors import (
    InvalidParameterError,
    MisalignedDataError,
    QuantResearchError,
)
from quant_research.vol.base import check_returns

FloatArray = npt.NDArray[np.float64]

VAR_LEVEL = 0.99  # backtesting level (Basel traffic light)
ES_LEVEL = 0.975  # FRTB expected shortfall level
REFIT_EVERY = 21  # trading days between refits, as Pillar 11 (ADR-0061)


class RiskModelError(QuantResearchError):
    """A risk model could not be estimated, or gives no finite answer (for example a GPD tail
    with shape xi >= 1, whose expected shortfall is infinite)."""


def check_level(level: float) -> float:
    """A confidence level strictly between 0.5 and 1."""
    lv = float(level)
    if not 0.5 < lv < 1.0:
        raise InvalidParameterError(f"level must be in (0.5, 1), got {level}")
    return lv


def check_start(returns: FloatArray, start: int, min_obs: int) -> None:
    """The first target day needs ``min_obs`` returns before it and must lie in the series."""
    if not min_obs <= start < returns.size:
        raise InvalidParameterError(
            f"start must be in [{min_obs}, {returns.size - 1}] (need {min_obs} returns of "
            f"history before the first forecast), got {start}"
        )


def prepare(returns: npt.ArrayLike, start: int, min_obs: int) -> FloatArray:
    """Validate returns (finite, 1-d, not all zero) and the first target day."""
    x = check_returns(returns, min_obs + 1)
    check_start(x, start, min_obs)
    return x


@dataclass(frozen=True)
class RefitRecord:
    """One refit: the first target day it serves, how many returns it used, and whether it
    failed (in which case the previous fit, if any, was kept)."""

    day: int
    nobs: int
    failed: bool
    reason: str = ""


@dataclass(frozen=True)
class RiskForecast:
    """VaR and ES forecasts for target days ``start .. start + len - 1`` (positive losses in
    decimal log-return units). ``refits`` is empty for models without parameters to fit."""

    start: int
    var99: FloatArray
    var975: FloatArray
    es975: FloatArray
    refits: tuple[RefitRecord, ...] = field(default=())

    def __post_init__(self) -> None:
        n = self.var99.size
        if not (self.var975.size == n and self.es975.size == n):
            raise MisalignedDataError("var99, var975 and es975 must have the same length")
        both = np.isfinite(self.var975) & np.isfinite(self.es975)
        if np.any(self.es975[both] < self.var975[both] - 1e-12):
            raise RiskModelError("ES below VaR at the same level: the forecast is inconsistent")

    def __len__(self) -> int:
        return int(self.var99.size)

    @property
    def failed_refits(self) -> int:
        return sum(r.failed for r in self.refits)

    def realised(self, returns: npt.ArrayLike) -> FloatArray:
        """The returns on the target days, aligned with the forecast rows."""
        x = np.asarray(returns, dtype=np.float64)
        if x.size != self.start + len(self):
            raise MisalignedDataError("returns do not match the forecast's target days")
        return x[self.start :]


class RiskMeasure(Protocol):
    """Something that forecasts one-day VaR and ES from past daily log returns."""

    @property
    def name(self) -> str:
        """Short label for tables and charts."""
        ...

    @property
    def min_obs(self) -> int:
        """Fewest returns needed before the first forecast."""
        ...

    def forecast(self, returns: FloatArray, start: int) -> RiskForecast:
        """VaR99, VaR97.5 and ES97.5 for target days ``start .. len(returns) - 1``."""
        ...
