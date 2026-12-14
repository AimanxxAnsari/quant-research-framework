"""Pillar 11: volatility models, rolling forecasts and forecast evaluation (ADR-0060, ADR-0061).

Units everywhere in this package: inputs are daily log returns (decimals, not percent), and a
variance forecast for horizon h is the expected sum of squared daily log returns over the next
h trading days. Annualise with 252 days only for display.
"""

from quant_research.vol.base import (
    FittedVolatility,
    VolatilityEstimationError,
    VolatilityModel,
)
from quant_research.vol.baselines import Ewma, RollingMean
from quant_research.vol.garch import Garch, GarchKind
from quant_research.vol.har import Har
from quant_research.vol.rolling import RollingForecasts, RollingSpec, rolling_forecasts

__all__ = [
    "Ewma",
    "FittedVolatility",
    "Garch",
    "GarchKind",
    "Har",
    "RollingForecasts",
    "RollingMean",
    "RollingSpec",
    "VolatilityEstimationError",
    "VolatilityModel",
    "core_models",
    "rolling_forecasts",
]


def core_models(
    horizons: tuple[int, ...] = (1, 5, 22), accept_boundary: bool = False
) -> list[VolatilityModel]:
    """The nine models agreed for the Pillar 11 comparison, in reporting order."""
    garch: list[VolatilityModel] = [
        Garch(kind, dist, accept_boundary=accept_boundary)
        for kind in ("garch", "gjr", "egarch")
        for dist in ("normal", "t")
    ]
    return [*garch, Har(horizons), Ewma(), RollingMean()]
