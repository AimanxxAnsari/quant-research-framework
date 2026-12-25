"""Probability integral transform (PIT) and the Berkowitz (2001) test for density forecasts.

If the predictive distribution F_t is right, u_t = F_t(y_t) is iid uniform on (0, 1)
(Diebold, Gunther and Tay 1998). Berkowitz maps it to z_t = Phi^-1(u_t), which is then iid
N(0, 1), and tests that against the AR(1) alternative

    z_t - mu = rho (z_(t-1) - mu) + e_t,   e_t ~ N(0, sigma^2)

with a likelihood ratio on three restrictions (mu = 0, rho = 0, sigma^2 = 1), chi-squared with
3 degrees of freedom. The likelihood here is conditional on the first observation (both
models use z_2 .. z_n), which makes the unrestricted fit plain OLS; for samples of a few
hundred this differs from the exact likelihood by one term.

In floating point a PIT saturates at exactly 1.0 once an outcome is more than about 8
standard deviations out, so u -> z loses the tail. For normal and Student-t forecasts the
normal scores are therefore computed directly (``z_normal``, ``z_t``, the latter in log space)
and tested with ``berkowitz_z``. ``berkowitz(u)`` is for PIT values from elsewhere; a PIT of
exactly 0 or 1 there raises rather than being clipped quietly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import ndtri_exp

from quant_research.forecast.errors import InvalidForecastError
from quant_research.forecast.scores import FloatArray, as_finite

MIN_BERKOWITZ_OBS = 20


def pit_normal(y: object, loc: object, scale: object) -> FloatArray:
    """PIT of outcomes under normal forecasts N(loc, scale^2)."""
    ya, mu, s = as_finite("y", y), as_finite("loc", loc), as_finite("scale", scale)
    if np.any(s <= 0):
        raise InvalidForecastError("scale must be positive")
    return np.asarray(stats.norm.cdf(ya, loc=mu, scale=s), dtype=np.float64)


def pit_t(y: object, loc: object, scale: object, df: object) -> FloatArray:
    """PIT of outcomes under Student-t forecasts (t scale, not standard deviation)."""
    ya, mu, s, d = (as_finite(n, v) for n, v in (("y", y), ("loc", loc), ("scale", scale),
                                                ("df", df)))  # fmt: skip
    if np.any(s <= 0) or np.any(d <= 0):
        raise InvalidForecastError("scale and df must be positive")
    return np.asarray(stats.t.cdf(ya, d, loc=mu, scale=s), dtype=np.float64)


def z_normal(y: object, loc: object, scale: object) -> FloatArray:
    """Normal scores Phi^-1(PIT) under normal forecasts: exactly (y - loc) / scale."""
    ya, mu, s = as_finite("y", y), as_finite("loc", loc), as_finite("scale", scale)
    if np.any(s <= 0):
        raise InvalidForecastError("scale must be positive")
    return np.asarray((ya - mu) / s, dtype=np.float64)


def z_t(y: object, loc: object, scale: object, df: object) -> FloatArray:
    """Normal scores Phi^-1(PIT) under Student-t forecasts, computed in log space.

    The lower tail uses log F(y) and the upper tail log(1 - F(y)), so neither saturates.
    """
    ya, mu, s, d = (as_finite(n, v) for n, v in (("y", y), ("loc", loc), ("scale", scale),
                                                ("df", df)))  # fmt: skip
    if np.any(s <= 0) or np.any(d <= 0):
        raise InvalidForecastError("scale and df must be positive")
    x = (ya - mu) / s
    lower = ndtri_exp(stats.t.logcdf(x, d))
    upper = -ndtri_exp(stats.t.logsf(x, d))
    return np.asarray(np.where(x < 0, lower, upper), dtype=np.float64)


@dataclass(frozen=True)
class BerkowitzResult:
    """Likelihood-ratio statistic, its chi-squared(3) p-value and the fitted AR(1) values."""

    lr: float
    p_value: float
    mu: float
    rho: float
    sigma2: float
    n: int


def berkowitz(u: object) -> BerkowitzResult:
    """Berkowitz test that PIT values ``u`` (in time order) are iid uniform.

    Needs at least ``MIN_BERKOWITZ_OBS`` values, all strictly inside (0, 1). For normal or
    Student-t forecasts prefer ``berkowitz_z`` on ``z_normal`` or ``z_t``.
    """
    ua = as_finite("u", u)
    if np.any((ua <= 0) | (ua >= 1)):
        raise InvalidForecastError("PIT values must lie strictly inside (0, 1)")
    return berkowitz_z(stats.norm.ppf(ua))


def berkowitz_z(z: object) -> BerkowitzResult:
    """Berkowitz likelihood-ratio test on normal scores ``z`` (in time order).

    H0: z iid N(0, 1). Alternative: Gaussian AR(1) with free mean, coefficient and variance.
    Returns LR ~ chi-squared(3) under H0, its p-value and the fitted values.
    """
    za = as_finite("z", z)
    if za.size < MIN_BERKOWITZ_OBS:
        raise InvalidForecastError(f"need at least {MIN_BERKOWITZ_OBS} values")
    x, yy = za[:-1], za[1:]
    design = np.column_stack([np.ones_like(x), x])
    (c, rho), *_ = np.linalg.lstsq(design, yy, rcond=None)
    resid = yy - c - rho * x
    sigma2 = float(np.mean(resid**2))
    if sigma2 <= 0:
        raise InvalidForecastError("normal scores are degenerate (zero residual variance)")
    if abs(1 - rho) < 1e-12:
        raise InvalidForecastError("fitted AR(1) has a unit root; the mean is undefined")
    m = yy.size
    ll_alt = -0.5 * m * (np.log(2 * np.pi * sigma2) + 1.0)
    ll_null = float(np.sum(stats.norm.logpdf(yy)))
    lr = max(2.0 * (ll_alt - ll_null), 0.0)
    mu = float(c / (1 - rho))
    return BerkowitzResult(lr, float(stats.chi2.sf(lr, 3)), mu, float(rho), sigma2, int(za.size))
