"""The simple regime every model has to beat: EWMA volatility above its own expanding median.

At the close of day t, with f_t the RiskMetrics EWMA forecast of day t+1's variance (the
Pillar 11 baseline, lambda 0.94, ADR-0061), the regime is turbulent when

    f_t > median(f_s for s <= t)

The median is expanding, so the rule uses no data after t. Days before ``min_history``
EWMA values exist have no regime (NaN).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant_research.errors import InvalidParameterError
from quant_research.regimes.base import FloatArray, check_returns
from quant_research.vol.baselines import Ewma


@dataclass(frozen=True)
class ThresholdConfig:
    """EWMA decay ``lam``, its start-up window, and the days of EWMA history needed before
    the median is trusted."""

    lam: float = 0.94
    init_window: int = 21
    min_history: int = 252

    def __post_init__(self) -> None:
        if self.min_history < 1:
            raise InvalidParameterError("min_history must be positive")


@dataclass(frozen=True)
class ThresholdRegime:
    """Per day (aligned with the returns): ``next_var`` the EWMA forecast for the next day,
    ``turbulent`` 1.0 or 0.0 (NaN before enough history)."""

    next_var: FloatArray
    turbulent: FloatArray


def vol_threshold(returns: npt.ArrayLike, cfg: ThresholdConfig | None = None) -> ThresholdRegime:
    """The volatility-threshold regime for every day of ``returns``."""
    cfg = cfg or ThresholdConfig()
    x = check_returns(returns, cfg.init_window + cfg.min_history)
    model = Ewma(cfg.lam, cfg.init_window)
    start = cfg.init_window - 1
    f = np.full(x.size, np.nan)
    f[start:] = model.fit(x).forecast(x, start, (1,))[:, 0]
    med = pd.Series(f).expanding(min_periods=cfg.min_history).median().to_numpy()
    turb = np.where(np.isnan(med), np.nan, (f > med).astype(np.float64))
    return ThresholdRegime(f, turb)
