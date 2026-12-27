"""Vasicek and CIR short-rate models: exact simulation, exact maximum likelihood, bond prices.

Rates are decimals per year (0.05 is 5%), continuously compounded; time steps dt and
maturities in years.

Vasicek (1977):  dr = kappa (theta - r) dt + sigma dW. The transition over dt is exactly
Gaussian AR(1): r' = theta + (r - theta) b + e, b = exp(-kappa dt),
var(e) = sigma^2 (1 - b^2) / (2 kappa). Conditional maximum likelihood is therefore OLS of r'
on r, mapped back to (kappa, theta, sigma).

CIR (Cox, Ingersoll and Ross 1985):  dr = kappa (theta - r) dt + sigma sqrt(r) dW. The
transition is a scaled non-central chi-square: 2 c r' ~ chi2'(4 kappa theta / sigma^2,
2 c r b), c = 2 kappa / (sigma^2 (1 - b)). Its log density uses the exponentially scaled
Bessel function ``ive``, which does not overflow for large arguments. The Feller condition
2 kappa theta >= sigma^2 keeps r away from zero.

Bond prices are the closed forms under the same parameters, read as risk-neutral (no market
price of risk is estimated). Parameters fitted to the physical series are not risk-neutral,
so pricing with them is an illustration, not a calibration to bond prices.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import ive

from quant_research.errors import EmptySeriesError, InvalidParameterError, MissingValuesError
from quant_research.portfolio.errors import EstimationError

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ShortRateParams:
    """Mean-reversion speed kappa (per year), long-run level theta and volatility sigma."""

    kappa: float
    theta: float
    sigma: float

    def __post_init__(self) -> None:
        if not (self.kappa > 0 and self.sigma > 0 and np.isfinite(self.theta)):
            raise InvalidParameterError("kappa and sigma must be positive and theta finite")


def _series(rates: npt.ArrayLike, dt: float, positive: bool = False) -> FloatArray:
    r = np.asarray(rates, dtype=float)
    if r.ndim != 1 or len(r) < 10:
        raise EmptySeriesError("need a 1-d series of at least 10 rates")
    if not np.isfinite(r).all():
        raise MissingValuesError("rates contain NaN")
    if not dt > 0:
        raise InvalidParameterError("dt must be positive")
    if positive and float(r.min()) <= 0.0:
        raise InvalidParameterError("CIR needs strictly positive rates")
    return r


def feller(p: ShortRateParams) -> bool:
    """True if 2 kappa theta >= sigma^2 (CIR stays strictly positive)."""
    return 2.0 * p.kappa * p.theta >= p.sigma**2


# ------------------------------------------------------------------ Vasicek


def vasicek_simulate(p: ShortRateParams, r0: float, dt: float, steps: int,
                     rng: np.random.Generator) -> FloatArray:  # fmt: skip
    """Exact simulation: ``steps + 1`` rates starting at ``r0``."""
    b = np.exp(-p.kappa * dt)
    sd = p.sigma * np.sqrt((1.0 - b * b) / (2.0 * p.kappa))
    z = rng.standard_normal(steps)
    r = np.empty(steps + 1)
    r[0] = r0
    for t in range(steps):
        r[t + 1] = p.theta + (r[t] - p.theta) * b + sd * z[t]
    return r


def vasicek_fit(rates: npt.ArrayLike, dt: float) -> ShortRateParams:
    """Exact conditional maximum likelihood (OLS of r_{t+1} on r_t, ML residual variance)."""
    r = _series(rates, dt)
    x, y = r[:-1], r[1:]
    xm, ym = x.mean(), y.mean()
    b = float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))
    if not 0.0 < b < 1.0:
        raise EstimationError(f"AR coefficient {b:.4f} is outside (0, 1): no mean reversion")
    a = ym - b * xm
    s2 = float(np.mean((y - a - b * x) ** 2))
    kappa = -np.log(b) / dt
    return ShortRateParams(float(kappa), float(a / (1.0 - b)),
                           float(np.sqrt(2.0 * kappa * s2 / (1.0 - b * b))))  # fmt: skip


def vasicek_loglik(p: ShortRateParams, rates: npt.ArrayLike, dt: float) -> float:
    """Exact conditional log likelihood of a Vasicek path (Gaussian AR(1) transitions)."""
    r = _series(rates, dt)
    b = np.exp(-p.kappa * dt)
    var = p.sigma**2 * (1.0 - b * b) / (2.0 * p.kappa)
    e = r[1:] - p.theta - (r[:-1] - p.theta) * b
    return float(-0.5 * np.sum(np.log(2.0 * np.pi * var) + e * e / var))


def vasicek_bond_price(p: ShortRateParams, r: float, maturity: npt.ArrayLike) -> FloatArray:
    """Zero-coupon bond price P(0, T) = A(T) exp(-B(T) r)."""
    t = np.asarray(maturity, dtype=float)
    if (t < 0).any():
        raise InvalidParameterError("maturity must be non-negative")
    k, th, s = p.kappa, p.theta, p.sigma
    big_b = -np.expm1(-k * t) / k
    log_a = (th - s * s / (2 * k * k)) * (big_b - t) - s * s * big_b**2 / (4 * k)
    out: FloatArray = np.exp(log_a - big_b * r)
    return out


# ------------------------------------------------------------------ CIR


def _cir_c(p: ShortRateParams, dt: float) -> tuple[float, float]:
    b = float(np.exp(-p.kappa * dt))
    return 2.0 * p.kappa / (p.sigma**2 * (1.0 - b)), b


def cir_simulate(p: ShortRateParams, r0: float, dt: float, steps: int,
                 rng: np.random.Generator) -> FloatArray:  # fmt: skip
    """Exact simulation from the non-central chi-square transition."""
    if r0 < 0:
        raise InvalidParameterError("r0 must be non-negative")
    c, b = _cir_c(p, dt)
    df = 4.0 * p.kappa * p.theta / p.sigma**2
    r = np.empty(steps + 1)
    r[0] = r0
    for t in range(steps):
        r[t + 1] = rng.noncentral_chisquare(df, 2.0 * c * r[t] * b) / (2.0 * c)
    return r


def cir_loglik(p: ShortRateParams, rates: npt.ArrayLike, dt: float) -> float:
    """Exact conditional log likelihood of a CIR path (density of r_{t+1} given r_t)."""
    r = _series(rates, dt, positive=True)
    c, b = _cir_c(p, dt)
    u, v = c * r[:-1] * b, c * r[1:]
    q = 2.0 * p.kappa * p.theta / p.sigma**2 - 1.0
    z = 2.0 * np.sqrt(u * v)
    log_bessel = np.log(ive(q, z)) + z
    terms = np.log(c) - u - v + 0.5 * q * np.log(v / u) + log_bessel
    if not np.isfinite(terms).all():
        raise EstimationError("CIR log likelihood is not finite at these parameters")
    return float(terms.sum())


def cir_fit(rates: npt.ArrayLike, dt: float) -> ShortRateParams:
    """Exact maximum likelihood, started from the Vasicek fit (same conditional mean) with
    sigma scaled by the average sqrt(r). Logs a warning if the fit breaks Feller."""
    r = _series(rates, dt, positive=True)
    start = vasicek_fit(r, dt)
    x0 = np.log([start.kappa, max(start.theta, 1e-4), start.sigma / np.sqrt(r.mean())])

    def nll(x: FloatArray) -> float:
        try:
            return -cir_loglik(ShortRateParams(*np.exp(x)), r, dt)
        except EstimationError:
            return 1e300

    res = minimize(nll, x0, method="Nelder-Mead",
                   options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 5000})  # fmt: skip
    if not res.success:
        raise EstimationError(f"CIR fit did not converge: {res.message}")
    p = ShortRateParams(*(float(v) for v in np.exp(res.x)))
    if not feller(p):
        log.warning("CIR fit breaks the Feller condition: 2 kappa theta < sigma^2")
    return p


def cir_bond_price(p: ShortRateParams, r: float, maturity: npt.ArrayLike) -> FloatArray:
    """Zero-coupon bond price P(0, T) = A(T) exp(-B(T) r)."""
    t = np.asarray(maturity, dtype=float)
    if (t < 0).any():
        raise InvalidParameterError("maturity must be non-negative")
    k, th, s = p.kappa, p.theta, p.sigma
    h = np.sqrt(k * k + 2 * s * s)
    e = np.expm1(h * t)
    den = 2 * h + (k + h) * e
    log_a = (2 * k * th / s**2) * (np.log(2 * h) + (k + h) * t / 2 - np.log(den))
    big_b = 2 * e / den
    out: FloatArray = np.exp(log_a - big_b * r)
    return out


def mc_bond_price(paths: npt.ArrayLike, dt: float) -> tuple[float, float]:
    """Monte Carlo price and its standard error from (paths, steps + 1) simulated short
    rates: mean of exp(-integral of r), the integral by the trapezoid rule."""
    x = np.asarray(paths, dtype=float)
    integral = dt * (x[:, 1:-1].sum(axis=1) + 0.5 * (x[:, 0] + x[:, -1]))
    disc = np.exp(-integral)
    return float(disc.mean()), float(disc.std(ddof=1) / np.sqrt(len(disc)))


Loglik = Callable[[ShortRateParams, npt.ArrayLike, float], float]


def standard_errors(loglik: Loglik, p: ShortRateParams, rates: npt.ArrayLike, dt: float,
                    rel_step: float = 1e-4) -> ShortRateParams:  # fmt: skip
    """Asymptotic standard errors of (kappa, theta, sigma) from the inverse of the observed
    information: the Hessian of minus the log likelihood at the estimate ``p``, by central
    differences with steps ``rel_step`` times each parameter. Raises ``EstimationError`` if
    that Hessian is not positive definite (``p`` is not a maximum)."""
    x = np.array([p.kappa, p.theta, p.sigma], dtype=float)
    h = rel_step * np.maximum(np.abs(x), 1e-8)

    def f(v: FloatArray) -> float:
        return -loglik(ShortRateParams(*(float(a) for a in v)), rates, dt)

    k = len(x)
    hess = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            val = f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)
            hess[i, j] = hess[j, i] = val / (4.0 * h[i] * h[j])
    try:
        np.linalg.cholesky(hess)
    except np.linalg.LinAlgError as exc:
        raise EstimationError("the information matrix is not positive definite") from exc
    se = np.sqrt(np.diag(np.linalg.inv(hess)))
    return ShortRateParams(float(se[0]), float(se[1]), float(se[2]))
