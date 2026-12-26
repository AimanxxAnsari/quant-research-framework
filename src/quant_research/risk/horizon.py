"""Multi-day VaR and ES by simulation, to test the square-root-of-time rule (10-day sensitivity).

Basel's old rule scales one-day VaR by sqrt(h). It is exact only for iid normal returns. Under
GARCH it misses two effects: volatility reverts to its long-run level over the h days (the
rule overstates risk from a high-volatility start and understates it from a calm one), and
fat-tailed daily shocks sum to a thinner-tailed h-day return (Danielsson and Zigrand 2006).
Here the h-day log return is simulated forward from today's conditional variance with the
model's own recursion, so both effects are in it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError
from quant_research.risk.base import FloatArray, check_level
from quant_research.risk.closed_form import sample_var_es
from quant_research.vol.simulate import GarchSpec


def simulate_h_day(
    spec: GarchSpec, s2_next: float, h: int, n: int, rng: np.random.Generator
) -> FloatArray:
    """``n`` draws of the sum of the next ``h`` daily log returns of a GARCH or GJR process
    whose next-day variance is ``s2_next`` (decimal units)."""
    if spec.kind == "egarch":
        raise InvalidParameterError("only GARCH and GJR are supported here")
    if not (s2_next > 0 and math.isfinite(s2_next)):
        raise InvalidParameterError("s2_next must be positive and finite")
    if h < 1 or n < 1000:
        raise InvalidParameterError("need h >= 1 and at least 1,000 simulations")
    s2 = np.full(n, float(s2_next))
    total = np.zeros(n)
    for _ in range(h):
        if spec.nu is None:
            z = rng.standard_normal(n)
        else:
            z = rng.standard_t(spec.nu, n) * math.sqrt((spec.nu - 2.0) / spec.nu)
        r = np.sqrt(s2) * z
        total += r
        s2 = spec.omega + (spec.alpha + spec.gamma * (r < 0)) * r * r + spec.beta * s2
    return total


def sqrt_time_ratio(
    spec: GarchSpec, s2_next: float, h: int, level: float, n: int, rng: np.random.Generator
) -> tuple[float, float]:
    """(true h-day VaR / (sqrt(h) x true 1-day VaR), same for ES) at ``level``."""
    check_level(level)
    one = sample_var_es(simulate_h_day(spec, s2_next, 1, n, rng), level)
    many = sample_var_es(simulate_h_day(spec, s2_next, h, n, rng), level)
    root = math.sqrt(h)
    return many[0] / (root * one[0]), many[1] / (root * one[1])


def garch_h_day_sums(params: Mapping[str, float], s2_next: float, z: npt.ArrayLike) -> FloatArray:
    """Sum of the next h daily log returns of a GARCH or GJR process for each row of ``z``
    (simulations, h): unit-variance innovations from any law (t, residual bootstrap, EVT).
    ``params`` holds omega, alpha, beta and optionally gamma for decimal returns (as
    ``FittedGarch.params``); ``s2_next`` is the next-day variance in decimal units. A fitted
    persistence at or above 1 is allowed: the recursion is only run for h steps."""
    draws = np.asarray(z, dtype=np.float64)
    omega, alpha, beta = params["omega"], params["alpha"], params["beta"]
    gamma = params.get("gamma", 0.0)
    if omega <= 0 or min(alpha, beta, alpha + gamma) < 0:
        raise InvalidParameterError("need omega > 0 and non-negative alpha, beta, alpha + gamma")
    if not (s2_next > 0 and math.isfinite(s2_next)):
        raise InvalidParameterError("s2_next must be positive and finite")
    if draws.ndim != 2 or not np.isfinite(draws).all():
        raise InvalidParameterError("z must be a finite (simulations, h) array")
    s2 = np.full(draws.shape[0], float(s2_next))
    total = np.zeros(draws.shape[0])
    for k in range(draws.shape[1]):
        r = np.sqrt(s2) * draws[:, k]
        total += r
        s2 = omega + (alpha + gamma * (r < 0)) * r * r + beta * s2
    return total
