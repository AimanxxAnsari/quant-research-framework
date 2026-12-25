"""Stress tests: historical windows, curve PCA shocks and reverse stress search.

Historical windows are dates only. Their losses on real books are computed in step 9.5,
after the pre-registration fixes the windows.

Curve shocks move yields by a multiple of one daily standard deviation of a curve PCA factor
(level, slope, curvature from ``pairs.pca.fit_curve_pca``), scaled by sqrt(horizon):

    dy = k * sd_j * sqrt(h) * W[:, j]

Bond positions then lose, per unit of book value, sum_i w_i (-D_i dy_i + C_i dy_i^2 / 2).

Reverse stress (Breuer, Jandacka, Rheinberger and Summer 2009): the worst loss among
scenarios x that are plausible, x' Sigma^{-1} x <= k^2. For a linear loss -w'x the answer is
closed form, x* = -k Sigma w / sqrt(w' Sigma w) with loss k sqrt(w' Sigma w); otherwise BFGS
searches the directions on the boundary of the region from that point. k comes from a
chi-square quantile, so a 99% region holds 99% of normal scenarios.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize, stats

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
)
from quant_research.pairs.pca import CurvePCA
from quant_research.risk.base import FloatArray, RiskModelError
from quant_research.risk.portfolio import check_covariance


@dataclass(frozen=True)
class StressWindow:
    """A named historical stress period (inclusive dates)."""

    name: str
    start: date
    end: date
    note: str = ""

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise InvalidParameterError(f"{self.name}: end must be after start")


# Proposed windows; the pre-registration (step 9.4) fixes them before any real-data number.
STRESS_WINDOWS = (
    StressWindow("1994 bond rout", date(1994, 2, 1), date(1994, 11, 30),
                 "Fed hiking cycle and a global bond sell-off"),
    StressWindow("2008 crisis", date(2008, 9, 1), date(2008, 12, 31),
                 "Lehman failure to year end; flight to quality and dollar squeeze"),
    StressWindow("March 2020", date(2020, 2, 20), date(2020, 4, 30),
                 "Covid crash and the Treasury market dash for cash"),
    StressWindow("2022 rates shock", date(2022, 1, 3), date(2022, 10, 31),
                 "Fed hiking cycle; bonds and most currencies fell against the dollar"),
)  # fmt: skip


@dataclass(frozen=True)
class WindowResult:
    """Loss over a window (positive = loss), worst day, maximum drawdown, days covered."""

    name: str
    total_loss: float
    worst_day: float
    max_drawdown: float
    days: int


def window_result(book_log_returns: pd.Series, window: StressWindow) -> WindowResult:
    """How a book's daily log returns behaved inside one stress window."""
    if not isinstance(book_log_returns.index, pd.DatetimeIndex):
        raise MisalignedDataError("book returns need a DatetimeIndex")
    s = book_log_returns.loc[pd.Timestamp(window.start) : pd.Timestamp(window.end)]
    if s.empty:
        raise EmptySeriesError(f"no returns inside the window {window.name}")
    if s.isna().any():
        raise MisalignedDataError(f"returns inside {window.name} contain NaN")
    path = np.concatenate([[0.0], s.cumsum().to_numpy()])
    drawdown = float(np.max(np.maximum.accumulate(path) - path))
    return WindowResult(
        window.name,
        total_loss=-float(np.expm1(path[-1])),
        worst_day=-float(np.expm1(s.min())),
        max_drawdown=-float(np.expm1(-drawdown)),
        days=int(s.size),
    )


# ------------------------------------------------------------------ curve shocks


def factor_sds(yield_changes: npt.ArrayLike, fit: CurvePCA) -> FloatArray:
    """Daily standard deviation of each PCA factor score, in the yields' units."""
    dy = np.asarray(yield_changes, dtype=np.float64)
    if dy.ndim != 2 or dy.shape[1] != fit.loadings.shape[0]:
        raise MisalignedDataError("yield changes need one column per tenor of the fit")
    return np.asarray((dy @ fit.loadings).std(axis=0, ddof=1))


def curve_shocks(fit: CurvePCA, sds: npt.ArrayLike, size: float, horizon: int = 1) -> FloatArray:
    """Yield shocks (factors, tenors): factor j moved by ``size`` daily sds, times sqrt(h)."""
    sd = np.asarray(sds, dtype=np.float64)
    if sd.shape != (fit.loadings.shape[1],) or np.any(sd <= 0):
        raise InvalidParameterError("one positive sd per factor is needed")
    if horizon < 1:
        raise InvalidParameterError("horizon must be at least one day")
    return np.asarray((fit.loadings * (size * sd * math.sqrt(horizon))).T)


def bond_book_pnl(
    dy: npt.ArrayLike,
    weights: npt.ArrayLike,
    durations: npt.ArrayLike,
    convexities: npt.ArrayLike | None = None,
) -> FloatArray:
    """Book return for yield shocks ``dy`` (scenarios, tenors) in decimal yield units:
    sum_i w_i (-D_i dy_i + C_i dy_i^2 / 2)."""
    y = np.atleast_2d(np.asarray(dy, dtype=np.float64))
    w, d = np.asarray(weights, dtype=np.float64), np.asarray(durations, dtype=np.float64)
    c = np.zeros_like(d) if convexities is None else np.asarray(convexities, dtype=np.float64)
    if not (w.shape == d.shape == c.shape == (y.shape[1],)):
        raise MisalignedDataError("weights, durations and convexities need one value per tenor")
    if np.any(d <= 0) or np.any(c < 0):
        raise InvalidParameterError("durations must be positive and convexities non-negative")
    return np.asarray((w * (-d * y + 0.5 * c * y * y)).sum(axis=1))


# ------------------------------------------------------------------ reverse stress


def plausibility_radius(dim: int, prob: float) -> float:
    """Mahalanobis radius holding ``prob`` of a d-dimensional normal: sqrt(chi2_d^{-1}(prob))."""
    if dim < 1 or not 0.0 < prob < 1.0:
        raise InvalidParameterError("need dim >= 1 and prob in (0, 1)")
    return math.sqrt(float(stats.chi2.ppf(prob, dim)))


@dataclass(frozen=True)
class ReverseStress:
    """The worst plausible scenario, its loss (positive) and its Mahalanobis distance."""

    scenario: FloatArray
    loss: float
    distance: float


def linear_reverse_stress(
    cov: npt.ArrayLike, weights: npt.ArrayLike, radius: float
) -> ReverseStress:
    """Closed form for a linear book with return w'x."""
    s = check_covariance(cov)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (s.shape[0],) or not radius > 0:
        raise InvalidParameterError("need one weight per factor and a positive radius")
    sd = math.sqrt(float(w @ s @ w))
    x = -radius * (s @ w) / sd
    return ReverseStress(x, radius * sd, radius)


def reverse_stress(
    cov: npt.ArrayLike,
    loss: Callable[[FloatArray], float],
    radius: float,
    start: npt.ArrayLike,
) -> ReverseStress:
    """Maximise ``loss(x)`` over x' Sigma^{-1} x <= radius^2, starting from ``start``.

    Assumes the worst point lies on the boundary of the region, which holds whenever the loss
    grows along every ray from the origin (any linear book, and books with positive
    convexity). The search then runs over directions only: x = L z with z = radius u / |u|
    (Sigma = L L'), by BFGS on the loss scaled by its size at the start. This needs no
    constraint handling, which made SLSQP fragile across platforms. Raises if the result is
    worse than the start, which would mean the boundary assumption failed."""
    s = check_covariance(cov)
    if not radius > 0:
        raise InvalidParameterError("radius must be positive")
    chol = np.linalg.cholesky(s)
    z0 = np.linalg.solve(chol, np.asarray(start, dtype=np.float64))
    if not np.linalg.norm(z0) > 0:
        raise InvalidParameterError("start must be a non-zero scenario")
    scale = max(abs(loss(chol @ z0)), 1e-300)

    def scenario(u: FloatArray) -> FloatArray:
        return np.asarray(chol @ (radius * u / np.linalg.norm(u)), dtype=np.float64)

    def neg_loss(u: FloatArray) -> float:
        return -loss(scenario(u)) / scale

    res = optimize.minimize(neg_loss, z0 / np.linalg.norm(z0), method="BFGS",
                            options={"gtol": 1e-10, "maxiter": 2000})  # fmt: skip
    x = scenario(np.asarray(res.x, dtype=np.float64))
    best = float(loss(x))
    start_on_edge = float(loss(scenario(z0)))
    if best < start_on_edge - 1e-12 * max(1.0, abs(start_on_edge)):
        raise RiskModelError(f"reverse stress search ended below its start: {res.message}")
    return ReverseStress(x, best, float(np.linalg.norm(np.linalg.solve(chol, x))))
