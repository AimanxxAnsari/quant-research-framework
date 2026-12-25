"""CORP reliability diagrams and the MCB / DSC / UNC decomposition (Dimitriadis, Gneiting
and Jordan 2021, PNAS).

CORP = consistent, optimally binned, reproducible, PAV-based. Instead of ad hoc bins, the
observed event frequency is estimated as a non-decreasing function of the forecast by
isotonic regression (pool-adjacent-violators, PAV). That gives the recalibrated forecast
``p_hat``. For any proper score S with mean score S_bar:

    S_bar(p) = MCB - DSC + UNC
    MCB = S_bar(p) - S_bar(p_hat)        miscalibration, >= 0
    DSC = S_bar(y_bar) - S_bar(p_hat)    discrimination, >= 0
    UNC = S_bar(y_bar)                   uncertainty of the outcomes alone

where ``y_bar`` is the event rate (the climatological forecast). The identity holds by algebra,
so it is exact up to floating-point rounding. For the Brier score UNC = y_bar (1 - y_bar).

Ties: forecasts with the same value are pooled first, so they always get the same
recalibrated value. PAV itself is scipy's ``isotonic_regression`` (C code, BSD); the tests
check it against a plain Python PAV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import xlogy

from quant_research.forecast.errors import InvalidForecastError
from quant_research.forecast.scores import FloatArray, binary_inputs

ScoreName = Literal["brier", "log"]


@dataclass(frozen=True)
class Reliability:
    """CORP reliability curve: each distinct forecast value and its recalibrated frequency."""

    forecast: FloatArray  # distinct forecast values, increasing
    observed: FloatArray  # PAV estimate of P(y = 1 | forecast), non-decreasing
    count: FloatArray  # how many forecasts had each value
    recalibrated: FloatArray  # p_hat for every original forecast, in input order


@dataclass(frozen=True)
class Decomposition:
    """Mean score and its CORP parts; ``score == mcb - dsc + unc`` up to rounding."""

    score: float
    mcb: float
    dsc: float
    unc: float
    n: int


def reliability(p: object, y: object) -> Reliability:
    """CORP reliability curve of probability forecasts ``p`` for outcomes ``y`` in {0, 1}."""
    pa, ya = binary_inputs(p, y)
    values, inverse, counts = np.unique(pa, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=ya) / counts
    fitted = np.asarray(isotonic_regression(means, weights=counts.astype(np.float64)).x,
                        dtype=np.float64)  # fmt: skip
    return Reliability(values, fitted, counts.astype(np.float64), fitted[inverse])


def _mean_score(name: ScoreName, p: FloatArray, y: FloatArray) -> float:
    if name == "brier":
        return float(np.mean((p - y) ** 2))
    # xlogy makes 0 * log 0 = 0, so a recalibrated value of exactly 0 or 1 is fine when the
    # outcomes in its block agree with it (PAV guarantees that).
    return float(np.mean(-(xlogy(y, p) + xlogy(1 - y, 1 - p))))


def decompose(p: object, y: object, score: ScoreName = "brier") -> Decomposition:
    """CORP decomposition of the mean Brier or log score into MCB, DSC and UNC.

    Raises ``InvalidForecastError`` for the log score if an outcome was given probability 0
    (the score would be infinite).
    """
    pa, ya = binary_inputs(p, y)
    if score not in ("brier", "log"):
        raise InvalidForecastError(f"score must be 'brier' or 'log', got {score!r}")
    if score == "log" and np.any(((pa == 0) & (ya == 1)) | ((pa == 1) & (ya == 0))):
        raise InvalidForecastError("an outcome given probability 0 happened: log score is inf")
    rec = reliability(pa, ya).recalibrated
    clim = np.full_like(pa, ya.mean())
    s, s_c, s_r = (_mean_score(score, q, ya) for q in (pa, rec, clim))
    return Decomposition(score=s, mcb=s - s_c, dsc=s_r - s_c, unc=s_r, n=int(pa.size))


def mcb_test(
    p: object, y: object, rng: np.random.Generator, n_sim: int = 199, score: ScoreName = "brier"
) -> float:
    """Monte Carlo p-value for H0: the forecasts are calibrated, P(y = 1 | p) = p.

    Under H0 the outcomes can be redrawn as y* ~ Bernoulli(p) with the forecasts held fixed;
    the p-value is the share of redraws whose MCB is at least the observed one, counting the
    observed sample itself (so it is never 0). This is the resampling idea behind CORP
    consistency bands.
    """
    pa, ya = binary_inputs(p, y)
    if n_sim < 19:
        raise InvalidForecastError("n_sim must be at least 19 for a 5% test")
    if score == "log" and np.any((pa == 0) | (pa == 1)):
        raise InvalidForecastError("the log-score test needs probabilities inside (0, 1)")
    observed = decompose(pa, ya, score).mcb
    sims = rng.random((n_sim, pa.size)) < pa
    null = np.array([decompose(pa, row.astype(np.float64), score).mcb for row in sims])
    return float((1 + np.sum(null >= observed - 1e-15)) / (n_sim + 1))
