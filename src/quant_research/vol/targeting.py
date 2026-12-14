"""Volatility targeting with a variance forecast, and how to judge it (step 11.4).

At the close of day t the weight is set from the forecast for day t+1 and earned on day t+1:

    w_t = min(cap, sigma_target / sigma_hat_{t+1}),   sigma_hat = sqrt(252 * V_hat_{t,1})

The position's daily return is w_t times the asset's simple excess return over cash, minus a
cost on the change in weight: c_t * |w_t - w_{t-1}|, where c_t is the one-way cost per unit
of notional traded at the close of day t, charged against day t+1.

Comparisons follow the pre-registration (docs/projects/pillar-11/PREREGISTRATION.md, section
5). Sharpe ratio, skewness and volatility of volatility do not change when returns are scaled
by a constant. Drawdown and the worst day do, so those are compared after scaling both return
series to the same full-sample volatility (for reporting only).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from arch.bootstrap import StationaryBootstrap
from scipy import stats

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.vol.base import FloatArray

DAYS = 252
VOL_WINDOW = 63  # one quarter, for the volatility of volatility
MATCHED_VOL = 0.10  # annual volatility both series are scaled to before drawdown comparisons
TREASURY_HALF_SPREAD_YIELD_BP = 0.25  # one-way cost in basis points of yield (assumption)


def _vec(x: npt.ArrayLike, what: str) -> FloatArray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise MisalignedDataError(f"{what} must be one-dimensional")
    if a.size == 0:
        raise EmptySeriesError(f"{what} is empty")
    if not np.isfinite(a).all():
        raise MissingValuesError(f"{what} contains NaN or infinite values")
    return a


def target_weights(
    next_day_variance: npt.ArrayLike, sigma_target: float, cap: float = 4.0
) -> FloatArray:
    """Weights from 1-day variance forecasts (daily units) and an annual volatility target."""
    v = _vec(next_day_variance, "next_day_variance")
    if np.any(v <= 0):
        raise InvalidParameterError("variance forecasts must be positive")
    if not (sigma_target > 0 and cap > 0):
        raise InvalidParameterError("sigma_target and cap must be positive")
    return np.minimum(cap, sigma_target / np.sqrt(DAYS * v))


def par_bond_duration(yield_dec: npt.ArrayLike, maturity: float) -> FloatArray:
    """Modified duration of a par bond with semiannual coupons: (1 - (1 + y/2)^(-2T)) / y.

    Tends to T as y -> 0 (computed with expm1 and log1p to stay accurate near zero).
    """
    y = _vec(yield_dec, "yield_dec")
    if maturity <= 0:
        raise InvalidParameterError("maturity must be positive")
    if np.any(y <= -2.0):
        raise InvalidParameterError("yields must be above -200%")
    out = np.full(y.size, float(maturity))
    nz = np.abs(y) > 1e-12
    yn = y[nz]
    out[nz] = -np.expm1(-2.0 * maturity * np.log1p(yn / 2.0)) / yn
    return out


def treasury_cost(yield_dec: npt.ArrayLike, maturity: float) -> FloatArray:
    """One-way cost per unit of notional: 0.25 bp of yield times the par-bond duration."""
    return TREASURY_HALF_SPREAD_YIELD_BP * 1e-4 * par_bond_duration(yield_dec, maturity)


@dataclass(frozen=True)
class TargetedRun:
    """Daily net returns of the position, the weights behind them and the turnover."""

    returns: FloatArray
    weights: FloatArray
    turnover: FloatArray


def run_targeting(
    weights: npt.ArrayLike, next_excess: npt.ArrayLike, cost: npt.ArrayLike | float
) -> TargetedRun:
    """Net returns when weight w[i] (set at close i) earns next_excess[i] (day i+1).

    ``cost`` is the one-way cost per unit of notional at each close (a scalar or one value
    per close). The first trade is from a flat position.
    """
    w = _vec(weights, "weights")
    r = _vec(next_excess, "next_excess")
    if w.shape != r.shape:
        raise MisalignedDataError("weights and next_excess must have the same length")
    c = np.broadcast_to(np.asarray(cost, dtype=np.float64), w.shape)
    if not np.isfinite(c).all() or np.any(c < 0):
        raise InvalidParameterError("costs must be finite and non-negative")
    turnover = np.abs(np.diff(w, prepend=0.0))
    return TargetedRun(w * r - c * turnover, w, turnover)


def _ann_vol(r: FloatArray) -> float:
    return float(np.std(r, ddof=1) * math.sqrt(DAYS))


def sharpe(r: npt.ArrayLike) -> float:
    """Annualised Sharpe ratio of daily excess returns."""
    a = _vec(r, "returns")
    sd = np.std(a, ddof=1)
    if sd == 0:
        raise InvalidParameterError("returns have no variance")
    return float(a.mean() / sd * math.sqrt(DAYS))


def vol_of_vol(r: npt.ArrayLike, window: int = VOL_WINDOW) -> float:
    """Standard deviation over mean of the rolling annualised volatility (scale-free)."""
    a = _vec(r, "returns")
    if a.size < 2 * window:
        raise EmptySeriesError(f"need at least {2 * window} returns")
    win = np.lib.stride_tricks.sliding_window_view(a, window)
    v = win.std(axis=1, ddof=1)
    return float(v.std(ddof=1) / v.mean())


def matched(r: npt.ArrayLike, target: float = MATCHED_VOL) -> FloatArray:
    """Returns scaled so their full-sample annualised volatility equals ``target``."""
    a = _vec(r, "returns")
    vol = _ann_vol(a)
    if vol == 0:
        raise InvalidParameterError("returns have no variance")
    return a * (target / vol)


def max_drawdown(r: npt.ArrayLike) -> float:
    """Largest peak-to-trough fall of wealth compounding the daily simple returns (positive)."""
    a = _vec(r, "returns")
    if np.any(a <= -1.0):
        raise InvalidParameterError("a daily return of -100% or worse wipes the position out")
    wealth = np.concatenate([[0.0], np.cumsum(np.log1p(a))])
    return float(-np.expm1(np.min(wealth - np.maximum.accumulate(wealth))))


def metrics(
    r: npt.ArrayLike, run: TargetedRun | None = None, cap: float | None = None
) -> dict[str, float]:
    """The pre-registered measures for one return series (and its weights, if targeted)."""
    a = _vec(r, "returns")
    out = {
        "sharpe": sharpe(a),
        "ann_vol": _ann_vol(a),
        "vol_of_vol": vol_of_vol(a),
        "skew": float(stats.skew(a)),
        "max_dd_matched": max_drawdown(matched(a)),
        "worst_1pct_matched": worst_1pct_matched(a),
    }
    if run is not None:
        out["turnover"] = float(run.turnover.mean())
        out["avg_leverage"] = float(run.weights.mean())
        out["at_cap"] = float(np.mean(np.isclose(run.weights, cap))) if cap else 0.0
    return out


@dataclass(frozen=True)
class PairedDiff:
    """stat(a) - stat(b), a two-sided bootstrap p-value and a 95% percentile interval."""

    diff: float
    p_value: float
    ci_low: float
    ci_high: float


StatFn = Callable[[FloatArray], float]


def bootstrap_difference(
    stat: StatFn,
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    block: int = 21,
    reps: int = 2000,
    seed: int = 2026,
) -> PairedDiff:
    """Stationary bootstrap of paired days (mean block ``block``), centred at the estimate:
    p = share of |d* - d| >= |d|."""
    x, y = _vec(a, "a"), _vec(b, "b")
    if x.shape != y.shape:
        raise MisalignedDataError("a and b must be the same length")
    if x.size < 10 * block:
        raise EmptySeriesError(f"need at least {10 * block} paired days")
    est = stat(x) - stat(y)
    bs = StationaryBootstrap(block, x, y, seed=seed)

    def both(u: FloatArray, v: FloatArray) -> FloatArray:
        return np.array([stat(u) - stat(v)])

    draws = bs.apply(both, reps)[:, 0]
    p = float(np.mean(np.abs(draws - est) >= abs(est)))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return PairedDiff(float(est), p, float(lo), float(hi))


def sharpe_difference(
    a: npt.ArrayLike, b: npt.ArrayLike, block: int = 21, reps: int = 2000, seed: int = 2026
) -> PairedDiff:
    """Sharpe(a) - Sharpe(b) with the paired stationary bootstrap (H4)."""
    return bootstrap_difference(sharpe, a, b, block, reps, seed)


def worst_1pct_matched(r: npt.ArrayLike) -> float:
    """1% quantile of daily returns after scaling to the matched volatility."""
    return float(np.quantile(matched(r), 0.01))
