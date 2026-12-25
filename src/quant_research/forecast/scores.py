"""Proper scoring rules, negatively oriented: lower is better for every score here.

Each function returns one score per forecast (an array), so callers can average, weight or
test differences. Inputs are checked at the boundary and bad ones raise
``InvalidForecastError``: a probability outside [0, 1], an outcome that is not 0 or 1, a
non-positive scale, mismatched lengths, NaN.

- ``brier(p, y)``: (p - y)^2 for yes/no events.
- ``log_score_binary(p, y)``: -log of the probability given to what happened.
- ``log_score_normal``, ``log_score_t``: -log predictive density at the outcome.
- ``pinball(y, q, tau)``: quantile (check) loss for the tau quantile.
- ``fz0(y, var, es, alpha)``: the FZ0 loss of Patton, Ziegel and Chen (2019) for VaR and
  expected shortfall together, consistent because (VaR, ES) is jointly elicitable (Fissler
  and Ziegel 2016).

Units: outcomes and forecasts share units (for example daily log returns as decimals). VaR and
ES follow the lower-tail return convention: both negative numbers, ES <= VaR < 0.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import stats
from scipy.special import xlogy

from quant_research.forecast.errors import InvalidForecastError

FloatArray = npt.NDArray[np.float64]


def as_finite(name: str, x: object) -> FloatArray:
    """1-D float array with at least one value and no NaN or infinity."""
    a = np.atleast_1d(np.asarray(x, dtype=np.float64))
    if a.ndim != 1 or a.size == 0:
        raise InvalidForecastError(f"{name} must be a non-empty 1-D array")
    if not np.all(np.isfinite(a)):
        raise InvalidForecastError(f"{name} contains NaN or infinite values")
    return a


def _same_length(**arrays: FloatArray) -> int:
    sizes = {k: v.size for k, v in arrays.items() if v.size != 1}
    if len(set(sizes.values())) > 1:
        raise InvalidForecastError(f"lengths do not match: {sizes}")
    return max((v.size for v in arrays.values()), default=0)


def binary_inputs(p: object, y: object) -> tuple[FloatArray, FloatArray]:
    """Checked forecast probabilities in [0, 1] and outcomes in {0, 1}, of equal length."""
    pa, ya = as_finite("p", p), as_finite("y", y)
    if pa.size != ya.size:
        raise InvalidForecastError(f"p has {pa.size} values and y has {ya.size}")
    if np.any((pa < 0) | (pa > 1)):
        raise InvalidForecastError("probabilities must lie in [0, 1]")
    if np.any((ya != 0) & (ya != 1)):
        raise InvalidForecastError("outcomes must be 0 or 1")
    return pa, ya


def brier(p: object, y: object) -> FloatArray:
    """Brier score (p - y)^2 per forecast, in [0, 1]."""
    pa, ya = binary_inputs(p, y)
    return (pa - ya) ** 2


def log_score_binary(p: object, y: object) -> FloatArray:
    """-[y log p + (1 - y) log(1 - p)] per forecast, in nats.

    Infinite when an event given probability 0 happens; that raises instead of returning inf,
    since a ledger mean of inf hides which forecast caused it.
    """
    pa, ya = binary_inputs(p, y)
    if np.any(((pa == 0) & (ya == 1)) | ((pa == 1) & (ya == 0))):
        raise InvalidForecastError("an outcome given probability 0 happened: log score is inf")
    return np.asarray(-(xlogy(ya, pa) + xlogy(1 - ya, 1 - pa)), dtype=np.float64)


def _positive(name: str, x: FloatArray) -> None:
    if np.any(x <= 0):
        raise InvalidForecastError(f"{name} must be positive")


def log_score_normal(y: object, loc: object, scale: object) -> FloatArray:
    """-log N(y; loc, scale^2) per forecast, in nats. ``scale`` is the standard deviation."""
    ya, mu, s = as_finite("y", y), as_finite("loc", loc), as_finite("scale", scale)
    _same_length(y=ya, loc=mu, scale=s)
    _positive("scale", s)
    return np.asarray(-stats.norm.logpdf(ya, loc=mu, scale=s), dtype=np.float64)


def log_score_t(y: object, loc: object, scale: object, df: object) -> FloatArray:
    """-log of the Student-t density per forecast, in nats. ``scale`` is the t scale, df > 0."""
    ya, mu, s, d = (as_finite(n, v) for n, v in (("y", y), ("loc", loc), ("scale", scale),
                                                ("df", df)))  # fmt: skip
    _same_length(y=ya, loc=mu, scale=s, df=d)
    _positive("scale", s)
    _positive("df", d)
    return np.asarray(-stats.t.logpdf(ya, d, loc=mu, scale=s), dtype=np.float64)


def _level(name: str, tau: float) -> None:
    if not (isinstance(tau, int | float) and 0.0 < tau < 1.0):
        raise InvalidForecastError(f"{name} must lie strictly inside (0, 1), got {tau!r}")


def pinball(y: object, q: object, tau: float) -> FloatArray:
    """Quantile loss (1{y < q} - tau)(q - y) per forecast, >= 0, in the units of y.

    Its expectation is minimised by the true tau quantile, so it is a proper score for
    quantile forecasts (and for VaR on its own).
    """
    _level("tau", tau)
    ya, qa = as_finite("y", y), as_finite("q", q)
    _same_length(y=ya, q=qa)
    return ((ya < qa).astype(np.float64) - tau) * (qa - ya)


def fz0(y: object, var: object, es: object, alpha: float) -> FloatArray:
    """FZ0 loss for a level-``alpha`` (VaR, ES) forecast of returns ``y``, per forecast.

        L = -1{y <= v}(v - y) / (alpha e) + v / e + log(-e) - 1

    with v the VaR and e the ES, both lower-tail return quantities: e <= v < 0. Lower is
    better; values can be negative, only differences mean anything. Patton, Ziegel and Chen
    (2019), equation (6).
    """
    _level("alpha", alpha)
    ya, v, e = as_finite("y", y), as_finite("var", var), as_finite("es", es)
    _same_length(y=ya, var=v, es=e)
    if np.any(v >= 0) or np.any(e > v):
        raise InvalidForecastError("FZ0 needs ES <= VaR < 0 (lower-tail return convention)")
    hit = (ya <= v).astype(np.float64)
    return -hit * (v - ya) / (alpha * e) + v / e + np.log(-e) - 1.0


def normal_var_es(alpha: float, loc: float = 0.0, scale: float = 1.0) -> tuple[float, float]:
    """True lower-tail VaR and ES of N(loc, scale^2) at level ``alpha`` (known answer)."""
    _level("alpha", alpha)
    if scale <= 0:
        raise InvalidForecastError("scale must be positive")
    z = float(stats.norm.ppf(alpha))
    return loc + scale * z, loc - scale * float(stats.norm.pdf(z)) / alpha
