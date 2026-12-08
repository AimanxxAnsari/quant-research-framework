"""Kalman filter and maximum likelihood for the Schwartz-Smith model (Schwartz and Smith 2000).

State x_t = (chi_t, xi_t), observed through log futures prices at several curve positions:

    transition:   x_t = c_t + G_t x_{t-1} + w_t,   G_t = diag(exp(-kappa dt), 1),
                  c_t = (0, mu_xi dt),  w_t ~ N(0, W(dt))   (exact, real-world measure)
    measurement:  y_t = d_t + Z_t x_t + v_t,       Z_t rows (exp(-kappa tau_i), 1),
                  d_t = A(tau_i) + s(T_i),          v_t ~ N(0, sigma_e^2 I)

The filter gives the exact Gaussian log likelihood; parameters are estimated by maximising it
over transformed values (logs for positive ones, artanh for rho), and standard errors come from
the inverse of a numerical Hessian of the negative log likelihood in the original units.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import minimize

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.futures.simulate import SchwartzSmith, Season, a_tau, step_covariance

FloatArray = npt.NDArray[np.float64]
NAMES = ("kappa", "sigma_chi", "lambda_chi", "mu_xi", "sigma_xi", "mu_xi_star", "rho", "sigma_e")
POSITIVE = {"kappa", "sigma_chi", "sigma_xi", "sigma_e"}
NO_SEASON = Season()


@dataclass(frozen=True)
class Panel:
    """Observations for the filter: dates, step lengths and per-date contract data."""

    dates: pd.DatetimeIndex
    dt: FloatArray  # years between consecutive observation dates (first entry unused)
    log_price: FloatArray  # dates x contracts
    tau: FloatArray  # dates x contracts, years to expiry
    month: FloatArray  # dates x contracts, delivery month (for the season)


def panel(futures: pd.DataFrame, positions: tuple[int, ...] = (1, 3, 6, 9, 12),
          every: int = 5) -> Panel:  # fmt: skip
    """Build the filter's input from the long futures table, keeping every ``every``-th date
    (5 = about weekly, as in Schwartz and Smith)."""
    if every < 1 or not positions:
        raise InvalidParameterError("need every >= 1 and at least one position")
    need = {"date", "position", "tau", "price", "delivery"}
    if not need <= set(futures.columns):
        raise MisalignedDataError(f"futures table lacks {sorted(need - set(futures.columns))}")
    f = futures[futures["position"].isin(positions)].copy()
    f["month"] = [d.month for d in f["delivery"]]
    wide = {c: f.pivot_table(index="date", columns="position", values=c, aggfunc="first")
            for c in ("price", "tau", "month")}  # fmt: skip
    absent = sorted(set(positions) - set(wide["price"].columns))
    if absent:
        raise MissingValuesError(f"positions {absent} are not in the futures table")
    dates = pd.DatetimeIndex(wide["price"].index)[::every]
    price = wide["price"].loc[dates, list(positions)].to_numpy(float)
    if np.isnan(price).any():
        raise MissingValuesError("a requested position is missing on some date")
    dt = np.concatenate([[0.0], np.diff(dates.values).astype("timedelta64[D]").astype(float) / 365])
    return Panel(dates, dt, np.log(price), wide["tau"].loc[dates, list(positions)].to_numpy(float),
                 wide["month"].loc[dates, list(positions)].to_numpy(float))  # fmt: skip


def log_likelihood(p: SchwartzSmith, sigma_e: float, data: Panel,
                   season: Season = NO_SEASON) -> float:  # fmt: skip
    """Exact Gaussian log likelihood of the panel under the model (prediction-error form)."""
    if sigma_e <= 0:
        raise InvalidParameterError("sigma_e must be positive")
    n, m = data.log_price.shape
    # start at the first date's cross-section (least squares) with a wide prior
    z0 = np.column_stack([np.exp(-p.kappa * data.tau[0]), np.ones(m)])
    d0 = a_tau(p, data.tau[0]) + season(data.month[0])
    x, *_ = np.linalg.lstsq(z0, data.log_price[0] - d0, rcond=None)
    cov = np.eye(2) * 1.0
    ll = 0.0
    eye = np.eye(m) * sigma_e**2
    for t in range(n):
        if t > 0:
            dt = float(data.dt[t])
            g = np.diag([np.exp(-p.kappa * dt), 1.0])
            x = g @ x + np.array([0.0, p.mu_xi * dt])
            cov = g @ cov @ g.T + step_covariance(p, dt)
        z = np.column_stack([np.exp(-p.kappa * data.tau[t]), np.ones(m)])
        d = a_tau(p, data.tau[t]) + season(data.month[t])
        err = data.log_price[t] - (d + z @ x)
        s = z @ cov @ z.T + eye
        chol = np.linalg.cholesky(s)
        sol = np.linalg.solve(chol, err)
        if t > 0:  # the first date only initialises the state
            ll -= 0.5 * (m * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(chol))) + sol @ sol)
        gain = cov @ z.T @ np.linalg.inv(s)
        x = x + gain @ err
        cov = (np.eye(2) - gain @ z) @ cov
    return float(ll)


def _unpack(theta: FloatArray) -> tuple[SchwartzSmith, float]:
    v = {
        k: float(np.exp(t)) if k in POSITIVE else float(t)
        for k, t in zip(NAMES, theta, strict=True)
    }
    v["rho"] = float(np.tanh(v["rho"]))
    sigma_e = v.pop("sigma_e")
    return SchwartzSmith(**v), sigma_e


def _pack(p: SchwartzSmith, sigma_e: float) -> FloatArray:
    v = {**{k: getattr(p, k) for k in NAMES[:-1]}, "sigma_e": sigma_e}
    return np.array([np.log(v[k]) if k in POSITIVE else (np.arctanh(v[k]) if k == "rho" else v[k])
                     for k in NAMES])  # fmt: skip


@dataclass(frozen=True)
class Fit:
    params: SchwartzSmith
    sigma_e: float
    stderr: dict[str, float]
    log_likelihood: float
    converged: bool


def _hessian(f: Callable[[FloatArray], float], x: FloatArray, step: FloatArray) -> FloatArray:
    """Central-difference Hessian of f at x."""
    k = len(x)
    h = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * step[i], np.eye(k)[j] * step[j]
            val = f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)
            h[i, j] = h[j, i] = val / (4 * step[i] * step[j])
    return h


def fit(data: Panel, start: SchwartzSmith, sigma_e0: float = 0.01,
        season: Season = NO_SEASON) -> Fit:  # fmt: skip
    """Maximum likelihood fit from a starting guess; standard errors in original units."""

    def nll(theta: FloatArray) -> float:
        try:
            p, se = _unpack(theta)
            return -log_likelihood(p, se, data, season)
        except (InvalidParameterError, np.linalg.LinAlgError):
            return 1e12

    res = minimize(nll, _pack(start, sigma_e0), method="L-BFGS-B")
    p, se = _unpack(res.x)
    est = np.array([*(getattr(p, k) for k in NAMES[:-1]), se])

    def nll_raw(v: FloatArray) -> float:
        try:
            q = SchwartzSmith(**dict(zip(NAMES[:-1], map(float, v[:-1]), strict=True)))
            return -log_likelihood(q, float(v[-1]), data, season)
        except (InvalidParameterError, np.linalg.LinAlgError):
            return 1e12

    step = np.maximum(np.abs(est) * 1e-3, 1e-5)
    cov = np.linalg.pinv(_hessian(nll_raw, est, step))
    stderr = {k: float(np.sqrt(max(cov[i, i], 0.0))) for i, k in enumerate(NAMES)}
    return Fit(p, se, stderr, -float(res.fun), bool(res.success))


def add_noise(data: Panel, sigma_e: float, seed: int) -> Panel:
    """The panel with iid measurement error added to every log price (the model's v_t)."""
    rng = np.random.default_rng(seed)
    return replace(data, log_price=data.log_price + rng.normal(0, sigma_e, data.log_price.shape))
