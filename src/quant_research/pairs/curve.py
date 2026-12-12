"""Turning a yield-space butterfly into positions in par-bond indices, and what trading costs.

A butterfly b = sum_i w_i y_i (belly weight +1, wings from ``pca.butterfly_weights``). Holding
notional n_i of a par bond with modified duration D_i gains about -n_i D_i dy_i, so choosing
n_i proportional to w_i / D_i makes the position gain about -c db for a constant c > 0: it is
long the belly and short the wings, and profits when b falls. The weights are scaled so the
gross notional, sum |n_i|, is 1.

Durations are those of a par bond (coupon = yield, semi-annual) at the given yield:

    D_mod = (1 - (1 + y/2)^(-2M)) / y,   with the limit M as y -> 0.

Costs (pre-registration section 5): one way, ``bp_of_yield`` basis points of yield times the
modified duration, as basis points of notional: 0.5 bp of yield for maturities up to 10 years
and 1 bp for 20 and 30 years.

Units: yields as decimals (0.04 = 4%), maturities in years, costs in basis points of notional.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError

FloatArray = npt.NDArray[np.float64]
SMALL_YIELD = 1e-8
LONG_END_YEARS = 20.0  # tenors at or beyond this pay the wider long-end cost
COST_BP_OF_YIELD = (0.5, 1.0)  # (up to 10 years, 20 and 30 years)


def par_modified_duration(y: npt.ArrayLike, maturity: npt.ArrayLike, freq: int = 2) -> FloatArray:
    """Modified duration (years) of a par bond with coupon equal to its yield y (decimal)."""
    ya = np.asarray(y, dtype=float)
    m = np.asarray(maturity, dtype=float)
    if freq < 1 or np.any(m <= 0):
        raise InvalidParameterError("need freq >= 1 and positive maturities")
    if not np.all(np.isfinite(ya)) or np.any(ya <= -freq):
        raise InvalidParameterError("yields must be finite and above -freq")
    small = np.abs(ya) < SMALL_YIELD
    safe = np.where(small, 1.0, ya)
    d = (1.0 - (1.0 + safe / freq) ** (-freq * m)) / safe
    return np.asarray(np.where(small, m, d), dtype=float)


def butterfly_bond_weights(w_yield: npt.ArrayLike, durations: npt.ArrayLike) -> FloatArray:
    """Index weights n_i proportional to w_i / D_i, scaled to gross 1 (long belly, short wings
    for a +1 position)."""
    w = np.asarray(w_yield, dtype=float)
    d = np.asarray(durations, dtype=float)
    if w.shape != d.shape or w.ndim != 1:
        raise InvalidParameterError("weights and durations must be 1-d and the same length")
    if np.any(d <= 0) or not np.all(np.isfinite(d)):
        raise InvalidParameterError("durations must be positive")
    n = w / d
    gross = float(np.abs(n).sum())
    if not gross > 0:
        raise InvalidParameterError("the butterfly has no weight on any tenor")
    return np.asarray(n / gross, dtype=float)


def treasury_cost_bps(maturity: float, duration: float) -> float:
    """One-way cost in basis points of notional for a par bond of this maturity and duration."""
    if not maturity > 0 or not duration > 0:
        raise InvalidParameterError("maturity and duration must be positive")
    short, long_ = COST_BP_OF_YIELD
    return float((long_ if maturity >= LONG_END_YEARS else short) * duration)
