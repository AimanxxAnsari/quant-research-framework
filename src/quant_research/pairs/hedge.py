"""Hedge ratios for a pair: rolling least squares and a Kalman filter.

Both estimate y_t = alpha_t + beta_t x_t + e_t from log prices, and both return, for each day t,
an estimate built only from data up to and including day t - 1. That is the ratio a trader could
have used on day t, so there is no look-ahead.

Rolling OLS: refit on the last ``window`` days, so a change in beta is picked up with a lag of
about half a window and the estimate is noisy when the window is short.

Kalman (as in Chan 2013, with the noise estimated rather than set by hand): the state
theta_t = (alpha_t, beta_t) follows a random walk,

    theta_t = theta_{t-1} + w_t,   w_t ~ N(0, diag(q_alpha^2, q_beta^2))
    y_t     = (1, x_t) theta_t + e_t,   e_t ~ N(0, r^2)

The prediction error v_t = y_t - (1, x_t) theta_{t|t-1} with variance F_t gives the exact
Gaussian log likelihood, maximised over (log q_alpha, log q_beta, log r). With q = 0 and a diffuse
start the filter is recursive least squares: theta_{t|t} equals OLS on the first t days.

The pair spread is usually autocorrelated, not white noise, so the Gaussian model is an
approximation; the likelihood then trades off tracking against noise rather than recovering a
true parameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from quant_research.errors import InvalidParameterError
from quant_research.pairs.screen import _check_pair

FloatArray = npt.NDArray[np.float64]
DIFFUSE = 1e6


@dataclass(frozen=True)
class HedgePath:
    """Per-day hedge estimates known before day t (NaN where none exists yet). For the Kalman
    filter, ``error`` is the one-step prediction error v_t and ``error_var`` its variance F_t."""

    alpha: FloatArray
    beta: FloatArray
    error: FloatArray
    error_var: FloatArray


def rolling_ols(y: npt.ArrayLike, x: npt.ArrayLike, window: int) -> HedgePath:
    """OLS of y on x over days t - window .. t - 1, reported on day t."""
    ya, xa = _check_pair(y, x)
    n = len(ya)
    if not 3 <= window < n:
        raise InvalidParameterError(f"window must be in [3, {n})")
    alpha, beta = np.full(n, np.nan), np.full(n, np.nan)
    # rolling sums: one pass, no refitting
    c = np.concatenate
    sx, sy = c([[0.0], np.cumsum(xa)]), c([[0.0], np.cumsum(ya)])
    sxx, sxy = c([[0.0], np.cumsum(xa * xa)]), c([[0.0], np.cumsum(xa * ya)])
    t = np.arange(window, n)
    lo = t - window
    mx, my = (sx[t] - sx[lo]) / window, (sy[t] - sy[lo]) / window
    vxx = (sxx[t] - sxx[lo]) / window - mx * mx
    vxy = (sxy[t] - sxy[lo]) / window - mx * my
    ok = vxx > 1e-14 * np.maximum(1.0, mx * mx)
    beta[t] = np.where(ok, vxy / np.where(ok, vxx, 1.0), np.nan)
    alpha[t] = my - beta[t] * mx
    err = ya - alpha - beta * xa
    return HedgePath(alpha=alpha, beta=beta, error=err, error_var=np.full(n, np.nan))


@dataclass(frozen=True)
class KalmanNoise:
    """Standard deviations of the daily state steps and of the observation noise."""

    q_alpha: float
    q_beta: float
    r: float

    def __post_init__(self) -> None:
        for name in ("q_alpha", "q_beta", "r"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise InvalidParameterError(f"{name} must be zero or positive, got {v}")
        if self.r == 0:
            raise InvalidParameterError("r must be positive")


FilterOut = tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]


def _filter(ya: FloatArray, xa: FloatArray, noise: KalmanNoise, prior_var: float) -> FilterOut:
    """Run the filter with plain floats (2 x 2, fast in a loop). Returns predicted alpha and
    beta, prediction errors and their variances, and filtered beta."""
    n = len(ya)
    a = b = 0.0
    p11, p12, p22 = prior_var, 0.0, prior_var
    qa, qb, rr = noise.q_alpha**2, noise.q_beta**2, noise.r**2
    pa, pb, v, f, fb = (np.empty(n) for _ in range(5))
    for t in range(n):
        if t > 0:  # predict: random walk adds the step variance
            p11, p22 = p11 + qa, p22 + qb
        xt = float(xa[t])
        pa[t], pb[t] = a, b
        h1, h2 = p11 + p12 * xt, p12 + p22 * xt  # P H'
        ft = h1 + h2 * xt + rr
        vt = float(ya[t]) - a - b * xt
        k1, k2 = h1 / ft, h2 / ft
        a, b = a + k1 * vt, b + k2 * vt
        p11, p12, p22 = p11 - k1 * h1, p12 - k1 * h2, p22 - k2 * h2
        v[t], f[t], fb[t] = vt, ft, b
    return pa, pb, v, f, fb


def kalman_hedge(y: npt.ArrayLike, x: npt.ArrayLike, noise: KalmanNoise,
                 burn_in: int = 20) -> HedgePath:  # fmt: skip
    """Predicted (alpha, beta) for each day from data up to the day before. The first
    ``burn_in`` days are NaN: the filter starts from a diffuse prior and needs data first."""
    ya, xa = _check_pair(y, x)
    if not 2 <= burn_in < len(ya):
        raise InvalidParameterError("burn_in must be at least 2 and shorter than the data")
    pa, pb, v, f, _ = _filter(ya, xa, noise, DIFFUSE)
    for arr in (pa, pb, v, f):
        arr[:burn_in] = np.nan
    return HedgePath(alpha=pa, beta=pb, error=v, error_var=f)


def kalman_filtered_beta(y: npt.ArrayLike, x: npt.ArrayLike, noise: KalmanNoise) -> FloatArray:
    """beta_{t|t}: the estimate after seeing day t (for tests; not tradeable on day t)."""
    ya, xa = _check_pair(y, x)
    return _filter(ya, xa, noise, DIFFUSE)[4]


def log_likelihood(y: npt.ArrayLike, x: npt.ArrayLike, noise: KalmanNoise,
                   burn_in: int = 20) -> float:  # fmt: skip
    """Gaussian log likelihood from the prediction errors, skipping the diffuse start."""
    ya, xa = _check_pair(y, x)
    _, _, v, f, _ = _filter(ya, xa, noise, DIFFUSE)
    v, f = v[burn_in:], f[burn_in:]
    return float(-0.5 * np.sum(np.log(2 * np.pi * f) + v * v / f))


def fit_kalman(y: npt.ArrayLike, x: npt.ArrayLike, burn_in: int = 20) -> KalmanNoise:
    """Maximum likelihood noise levels, searched on log scales from a data-based start."""
    ya, xa = _check_pair(y, x)
    resid_sd = float(np.std(ya - np.polyval(np.polyfit(xa, ya, 1), xa)))
    start = np.log([resid_sd * 0.01, 0.01 * resid_sd / max(float(np.std(xa)), 1e-12), resid_sd])

    def nll(theta: FloatArray) -> float:
        qa, qb, r = np.exp(np.clip(theta, -30.0, 5.0))
        return -log_likelihood(ya, xa, KalmanNoise(float(qa), float(qb), float(r)), burn_in)

    res = minimize(nll, start, method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})  # fmt: skip
    qa, qb, r = np.exp(np.clip(res.x, -30.0, 5.0))
    return KalmanNoise(float(qa), float(qb), float(r))
