"""Judging variance forecasts against a noisy proxy (step 11.2).

The true variance is never seen. We compare a forecast f with a proxy y that is unbiased but
noisy: the sum of squared daily returns over the forecast horizon. Patton (2011) shows that
only some losses rank forecasts the same way with the proxy as with the true variance. Those
"robust" losses are used for every real-data decision; the others are kept to show the trap.

    MSE      (y - f)^2                      robust
    QLIKE    y/f + ln f                     robust   (Patton's y/f - ln(y/f) - 1, minus a
                                                      term in y alone, so it also accepts
                                                      y = 0; differences are identical)
    MAE      |y - f|                        not robust (rewards the median of y)
    MSE-log  (ln y - ln f)^2                not robust (rewards exp E[ln y])
    MSE-SD   (sqrt y - sqrt f)^2            not robust (rewards (E sqrt y)^2)

If y = sigma^2 X / m with X chi-squared on m degrees of freedom (m iid normal returns with
variance sigma^2 / m each), the forecast k sigma^2 that minimises each expected loss has a
closed form for k (``optimal_scale``). Robust losses give k = 1 at every m.

Inference: Mincer-Zarnowitz regressions and Diebold-Mariano tests use Newey-West standard
errors with at least h - 1 lags, because h-day targets overlap. The Model Confidence Set is
``arch``'s (Hansen, Lunde and Nason 2011) with a block bootstrap at least h days long.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from arch.bootstrap import MCS
from scipy import optimize, special, stats

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.vol.base import FloatArray

LossFn = Callable[[FloatArray, FloatArray], FloatArray]


def _mse(f: FloatArray, y: FloatArray) -> FloatArray:
    return (y - f) ** 2


def _qlike(f: FloatArray, y: FloatArray) -> FloatArray:
    return y / f + np.log(f)


def _mae(f: FloatArray, y: FloatArray) -> FloatArray:
    return np.abs(y - f)


def _mse_log(f: FloatArray, y: FloatArray) -> FloatArray:
    if np.any(y <= 0):
        raise InvalidParameterError("MSE-log needs a strictly positive proxy")
    return (np.log(y) - np.log(f)) ** 2


def _mse_sd(f: FloatArray, y: FloatArray) -> FloatArray:
    return (np.sqrt(y) - np.sqrt(f)) ** 2


@dataclass(frozen=True)
class Loss:
    name: str
    fn: LossFn
    robust: bool


LOSSES: dict[str, Loss] = {
    "MSE": Loss("MSE", _mse, True),
    "QLIKE": Loss("QLIKE", _qlike, True),
    "MAE": Loss("MAE", _mae, False),
    "MSE-log": Loss("MSE-log", _mse_log, False),
    "MSE-SD": Loss("MSE-SD", _mse_sd, False),
}
ROBUST = tuple(k for k, v in LOSSES.items() if v.robust)


def _pair(forecast: npt.ArrayLike, proxy: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    f = np.asarray(forecast, dtype=np.float64)
    y = np.asarray(proxy, dtype=np.float64)
    if f.shape != y.shape:
        raise MisalignedDataError(f"forecast shape {f.shape} differs from proxy {y.shape}")
    if f.size == 0:
        raise EmptySeriesError("no forecasts to evaluate")
    if not (np.isfinite(f).all() and np.isfinite(y).all()):
        raise MissingValuesError("forecasts and proxy must be finite (drop NaNs first)")
    if np.any(f <= 0):
        raise InvalidParameterError("variance forecasts must be positive")
    if np.any(y < 0):
        raise InvalidParameterError("a variance proxy cannot be negative")
    return f, y


def loss(name: str, forecast: npt.ArrayLike, proxy: npt.ArrayLike) -> FloatArray:
    """Loss of each forecast against its proxy, element by element."""
    if name not in LOSSES:
        raise InvalidParameterError(f"unknown loss {name!r}; known: {', '.join(LOSSES)}")
    f, y = _pair(forecast, proxy)
    return LOSSES[name].fn(f, y)


def realised_target(returns: pd.Series, horizon: int) -> pd.Series:
    """Sum of squared returns over days o+1 .. o+h, indexed by the origin o (NaN at the end)."""
    if horizon < 1:
        raise InvalidParameterError("horizon must be positive")
    r2 = returns.astype(float) ** 2
    if r2.isna().any():
        raise MissingValuesError("returns contain NaNs")
    return r2.rolling(horizon).sum().shift(-horizon).rename(f"target_{horizon}d")


# ---------------------------------------------------------------- optimal scale


def optimal_scale(name: str, m: int) -> float:
    """k minimising E L(k sigma^2, sigma^2 X/m), X ~ chi-squared(m): what a loss rewards."""
    if m < 1:
        raise InvalidParameterError("m must be positive")
    if name in ("MSE", "QLIKE"):
        return 1.0
    if name == "MAE":
        return float(stats.chi2.median(m)) / m
    if name == "MSE-log":
        return math.exp(special.digamma(m / 2.0) + math.log(2.0 / m))
    if name == "MSE-SD":
        log_e_sqrt = 0.5 * math.log(2.0 / m) + special.gammaln((m + 1) / 2) - special.gammaln(m / 2)
        return math.exp(2.0 * log_e_sqrt)
    raise InvalidParameterError(f"unknown loss {name!r}")


def empirical_optimal_scale(name: str, forecast: npt.ArrayLike, proxy: npt.ArrayLike) -> float:
    """The scale k in [0.01, 5] that minimises the average loss of k * forecast."""
    f, y = _pair(forecast, proxy)
    fn = LOSSES[name].fn if name in LOSSES else None
    if fn is None:
        raise InvalidParameterError(f"unknown loss {name!r}")
    res = optimize.minimize_scalar(
        lambda k: float(np.mean(fn(k * f, y))), bounds=(0.01, 5.0), method="bounded",
        options={"xatol": 1e-6},
    )  # fmt: skip
    return float(res.x)


# ---------------------------------------------------------------- inference


def newey_west_lags(n: int, horizon: int = 1) -> int:
    """floor(4 (n/100)^(2/9)), and never fewer than h - 1 for overlapping h-day targets."""
    return max(int(4.0 * (n / 100.0) ** (2.0 / 9.0)), horizon - 1)


def _long_run_variance(u: FloatArray, lags: int) -> float:
    """Newey-West (Bartlett) long-run variance of a demeaned series."""
    u = u - u.mean()
    n = u.size
    lrv = float(u @ u) / n
    for j in range(1, lags + 1):
        lrv += 2.0 * (1.0 - j / (lags + 1)) * float(u[j:] @ u[:-j]) / n
    return lrv


@dataclass(frozen=True)
class MZResult:
    """y = a + b f + e. A good forecast has a = 0 and b = 1; ``p_value`` tests both jointly."""

    intercept: float
    slope: float
    se_intercept: float
    se_slope: float
    wald: float
    p_value: float
    r2: float
    lags: int


def mincer_zarnowitz(forecast: npt.ArrayLike, proxy: npt.ArrayLike, horizon: int = 1) -> MZResult:
    """OLS of the proxy on the forecast, Newey-West covariance, Wald test of (a, b) = (0, 1)."""
    f, y = _pair(forecast, proxy)
    n = f.size
    if n < 30:
        raise EmptySeriesError(f"need at least 30 forecasts, got {n}")
    x = np.column_stack([np.ones(n), f])
    xtx_inv = np.linalg.inv(x.T @ x)
    theta = xtx_inv @ x.T @ y
    e = y - x @ theta
    lags = newey_west_lags(n, horizon)
    g = x * e[:, None]
    s = g.T @ g
    for j in range(1, lags + 1):
        gamma = g[j:].T @ g[:-j]
        s += (1.0 - j / (lags + 1)) * (gamma + gamma.T)
    cov = xtx_inv @ s @ xtx_inv
    d = theta - np.array([0.0, 1.0])
    wald = float(d @ np.linalg.solve(cov, d))
    r2 = 1.0 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    se = np.sqrt(np.diag(cov))
    return MZResult(float(theta[0]), float(theta[1]), float(se[0]), float(se[1]), wald,
                    float(stats.chi2.sf(wald, 2)), r2, lags)  # fmt: skip


@dataclass(frozen=True)
class DMResult:
    """Mean of loss_a - loss_b; positive means b forecasts better. Two-sided p-value."""

    mean_diff: float
    stat: float
    p_value: float
    lags: int


def diebold_mariano(loss_a: npt.ArrayLike, loss_b: npt.ArrayLike, horizon: int = 1) -> DMResult:
    """Diebold-Mariano test of equal expected loss, Newey-West variance, t(n-1) reference."""
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise MisalignedDataError("losses must be one-dimensional and the same length")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise MissingValuesError("losses must be finite")
    if a.size < 30:
        raise EmptySeriesError(f"need at least 30 losses, got {a.size}")
    d = a - b
    lags = newey_west_lags(d.size, horizon)
    lrv = _long_run_variance(d, lags)
    if lrv <= 0:
        raise InvalidParameterError("the loss differences have no variance; the forecasts agree")
    stat = float(d.mean() / math.sqrt(lrv / d.size))
    return DMResult(float(d.mean()), stat, float(2.0 * stats.t.sf(abs(stat), d.size - 1)), lags)


@dataclass(frozen=True)
class MCSResult:
    """Models kept in the confidence set at level 1 - ``size``, and every model's MCS p-value."""

    included: tuple[str, ...]
    pvalues: pd.Series
    size: float


def model_confidence_set(
    losses: pd.DataFrame,
    size: float = 0.10,
    horizon: int = 1,
    reps: int = 1000,
    seed: int = 0,
) -> MCSResult:
    """Hansen, Lunde and Nason (2011) with the range statistic and a stationary bootstrap.

    The mean block length is the larger of h and n^(1/3), so overlapping targets stay
    together inside a block.
    """
    if not 0.0 < size < 1.0:
        raise InvalidParameterError("size must be in (0, 1)")
    if losses.shape[1] < 2:
        raise InvalidParameterError("need at least two models")
    if losses.isna().any().any():
        raise MissingValuesError("losses contain NaNs; align the forecasts first")
    n = len(losses)
    if n < 30:
        raise EmptySeriesError(f"need at least 30 rows, got {n}")
    block = max(horizon, math.ceil(n ** (1.0 / 3.0)))
    mcs = MCS(losses, size=size, reps=reps, block_size=block, method="r", seed=seed)
    mcs.compute()
    pv = mcs.pvalues.iloc[:, 0].reindex(losses.columns).rename("mcs_p")
    return MCSResult(tuple(str(c) for c in mcs.included), pv, size)
