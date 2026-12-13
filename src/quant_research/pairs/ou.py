"""Ornstein-Uhlenbeck fit for a spread and the Avellaneda-Lee s-score.

A daily-sampled OU process is an AR(1): X_t = c + phi X_{t-1} + sigma e_t. From it

    mean m = c / (1 - phi),  half-life = ln(1/2) / ln(phi) days,
    equilibrium sd sigma_eq = sigma / sqrt(1 - phi^2),
    s-score s_t = (X_t - m) / sigma_eq   (Avellaneda and Lee 2010).

OLS phi is biased towards zero in short samples (Kendall 1954: E[phi_hat] - phi is about
-(1 + 3 phi) / n), so short windows make reversion look faster than it is. ``bias_correct``
adds (1 + 3 phi_hat) / n back, capped just below one. A fit with phi >= 1 (no reversion) has
an infinite half-life and no s-score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError
from quant_research.pairs.screen import _check_levels

FloatArray = npt.NDArray[np.float64]
PHI_CAP = 1.0 - 1e-6


@dataclass(frozen=True)
class OUFit:
    """AR(1) / OU estimates in daily units. ``half_life`` is inf when phi >= 1."""

    phi: float
    mean: float
    sigma: float
    sigma_eq: float
    half_life: float


def fit_ou(spread: npt.ArrayLike, bias_correct: bool = False) -> OUFit:
    """Fit X_t = c + phi X_{t-1} + noise by OLS (optionally Kendall bias-corrected)."""
    x = _check_levels(spread, "spread")
    if x.ndim != 1:
        raise InvalidParameterError("spread must be one-dimensional")
    lag, cur = x[:-1], x[1:]
    lm, cm = lag.mean(), cur.mean()
    phi = float(np.sum((lag - lm) * (cur - cm)) / np.sum((lag - lm) ** 2))
    if bias_correct:
        phi = min(phi + (1.0 + 3.0 * phi) / len(cur), PHI_CAP)
    c = cm - phi * lm
    sigma = float(np.std(cur - c - phi * lag, ddof=2))
    if 0.0 < phi < 1.0:
        mean = c / (1.0 - phi)
        return OUFit(phi, float(mean), sigma, sigma / math.sqrt(1.0 - phi * phi),
                     math.log(0.5) / math.log(phi))  # fmt: skip
    return OUFit(phi, float("nan"), sigma, float("inf"), float("inf"))


def rolling_s_score(
    spread: npt.ArrayLike,
    window: int,
    bias_correct: bool = False,
    max_half_life: float = math.inf,
) -> FloatArray:
    """s-score of day t from an OU fit on days t - window + 1 .. t (the score can use today's
    spread; the position it triggers applies from the next day). NaN before a full window,
    where the fit shows no mean reversion, and where the fitted half-life (days) is above
    ``max_half_life`` (Avellaneda and Lee drop names that revert too slowly)."""
    x = _check_levels(spread, "spread")
    if not 30 <= window <= len(x):
        raise InvalidParameterError(f"window must be in [30, {len(x)}]")
    if not max_half_life > 0:
        raise InvalidParameterError("max_half_life must be positive")
    out = np.full(len(x), np.nan)
    for t in range(window - 1, len(x)):
        seg = x[t - window + 1 : t + 1]
        if not np.isfinite(seg).all() or np.ptp(seg) == 0:
            continue
        f = fit_ou(seg, bias_correct)
        if math.isfinite(f.sigma_eq) and f.sigma_eq > 0 and f.half_life <= max_half_life:
            out[t] = (x[t] - f.mean) / f.sigma_eq
    return out
