"""Pillar 13: regime models (ADR-0080, ADR-0081).

Units everywhere in this package: inputs are daily log returns as decimals. State means and
sigmas are per day. States are labelled by variance, lowest first, so state 0 is the calm
regime. Only filtered probabilities from parameters fitted on data up to the same day may feed
a decision (see ``realtime``); smoothed probabilities and Viterbi paths are description only.
"""

from quant_research.regimes.base import RegimeEstimationError
from quant_research.regimes.em import EMConfig, MarkovSwitchingFit, fit_markov_switching
from quant_research.regimes.markov import (
    FilterResult,
    MarkovSwitchingParams,
    SmoothResult,
    hamilton_filter,
    kim_smoother,
    smooth,
    viterbi,
)
from quant_research.regimes.realtime import RealTimeRegimes, RefitSpec, realtime_probabilities

__all__ = [
    "EMConfig",
    "FilterResult",
    "MarkovSwitchingFit",
    "MarkovSwitchingParams",
    "RealTimeRegimes",
    "RefitSpec",
    "RegimeEstimationError",
    "SmoothResult",
    "fit_markov_switching",
    "hamilton_filter",
    "kim_smoother",
    "realtime_probabilities",
    "smooth",
    "viterbi",
]
