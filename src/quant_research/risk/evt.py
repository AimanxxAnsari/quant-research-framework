"""Peaks over threshold: a generalised Pareto tail for losses (McNeil and Frey 2000).

Losses y (positive = bad) above a high threshold u are modelled as u + GPD(xi, beta):

    P(Y - u <= e | Y > u) = 1 - (1 + xi e / beta)^(-1/xi)       (xi != 0)

With N_u of n observations above u, the tail estimator gives, for a confidence level a and
tail probability p = 1 - a < N_u / n:

    VaR_a = u + beta / xi * ((n p / N_u)^(-xi) - 1)
    ES_a  = (VaR_a + beta - xi u) / (1 - xi)                     (needs xi < 1)

and the exponential limits (u - beta ln(n p / N_u), ES = VaR + beta) when xi is near 0. A
Pareto tail with index alpha has xi = 1 / alpha. The fit is maximum likelihood with the
location fixed at zero (scipy ``genpareto``).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

from quant_research.errors import EmptySeriesError, InvalidParameterError, MissingValuesError
from quant_research.risk.base import RiskModelError, check_level

XI_ZERO = 1e-8  # below this |xi| the exponential limit is used
MIN_EXCEEDANCES = 30  # fewer than this and the two-parameter fit is too noisy to trust


@dataclass(frozen=True)
class GpdTail:
    """A fitted loss tail: threshold u, shape xi, scale beta, n_exceed of n observations."""

    threshold: float
    xi: float
    beta: float
    n_exceed: int
    n: int

    def __post_init__(self) -> None:
        if not self.beta > 0:
            raise InvalidParameterError("GPD scale beta must be positive")
        if not 0 < self.n_exceed <= self.n:
            raise InvalidParameterError("need 0 < n_exceed <= n")

    def var(self, level: float) -> float:
        """Loss quantile at ``level``; only valid inside the fitted tail."""
        p = 1.0 - check_level(level)
        ratio = self.n * p / self.n_exceed
        if ratio >= 1.0:
            raise InvalidParameterError(
                f"level {level} is not in the fitted tail (tail share {self.n_exceed / self.n:.3f})"
            )
        if abs(self.xi) < XI_ZERO:
            return self.threshold - self.beta * math.log(ratio)
        return self.threshold + self.beta / self.xi * math.expm1(-self.xi * math.log(ratio))

    def es(self, level: float) -> float:
        """Mean loss beyond VaR at ``level``; infinite (an error) when xi >= 1."""
        if self.xi >= 1.0:
            msg = f"GPD shape xi = {self.xi:.3f} >= 1: expected shortfall is infinite"
            raise RiskModelError(msg)
        v = self.var(level)
        return (v + self.beta - self.xi * self.threshold) / (1.0 - self.xi)


def fit_gpd_tail(losses: npt.ArrayLike, tail_share: float = 0.10) -> GpdTail:
    """Fit a GPD to the largest ``tail_share`` of ``losses`` (positive = loss).

    The threshold is the (1 - tail_share) sample quantile. Raises ``RiskModelError`` if the
    optimiser gives a non-finite or non-positive scale."""
    y = np.asarray(losses, dtype=np.float64)
    if y.ndim != 1 or y.size == 0:
        raise EmptySeriesError("need a non-empty one-dimensional array of losses")
    if not np.isfinite(y).all():
        raise MissingValuesError("losses contain NaN or infinite values")
    if not 0.0 < tail_share < 0.5:
        raise InvalidParameterError("tail_share must be in (0, 0.5)")
    u = float(np.quantile(y, 1.0 - tail_share))
    exceed = y[y > u] - u
    if exceed.size < MIN_EXCEEDANCES:
        raise EmptySeriesError(
            f"only {exceed.size} exceedances over the threshold, need {MIN_EXCEEDANCES}"
        )
    with warnings.catch_warnings():
        # scipy warns about poor convergence; the checks below catch a fit that is really bad
        warnings.simplefilter("ignore", RuntimeWarning)
        xi, _, beta = stats.genpareto.fit(exceed, floc=0.0)
    if not (math.isfinite(xi) and math.isfinite(beta) and beta > 0):
        raise RiskModelError(f"GPD fit failed (xi={xi}, beta={beta})")
    return GpdTail(u, float(xi), float(beta), int(exceed.size), int(y.size))
