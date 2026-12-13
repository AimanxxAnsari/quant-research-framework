"""Simulated GARCH, GJR and EGARCH returns with known parameters, for known-answer tests.

Same equations and parameter names as ``vol.garch`` (decimal daily log returns). Returns the
returns and the true conditional variance of each day, which is known at the close of the
day before: the ideal forecast that real data never shows us.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from quant_research.errors import InvalidParameterError
from quant_research.vol.base import FloatArray
from quant_research.vol.garch import E_ABS_Z, LOG_SCALE2, SCALE, FittedGarch, Garch, GarchKind


@dataclass(frozen=True)
class GarchSpec:
    """Parameters for decimal daily returns. ``nu=None`` gives normal errors."""

    kind: GarchKind = "garch"
    omega: float = 2e-6
    alpha: float = 0.08
    gamma: float = 0.0
    beta: float = 0.90
    nu: float | None = 6.0

    def __post_init__(self) -> None:
        if self.kind not in ("garch", "gjr", "egarch"):
            raise InvalidParameterError(f"unknown GARCH kind {self.kind!r}")
        if self.nu is not None and self.nu <= 2.0:
            raise InvalidParameterError("nu must exceed 2 so the errors have a variance")
        if self.kind == "egarch":
            if not abs(self.beta) < 1.0:
                raise InvalidParameterError("EGARCH needs |beta| < 1")
            return
        if self.omega <= 0 or self.alpha < 0 or self.beta < 0 or self.alpha + self.gamma < 0:
            raise InvalidParameterError("need omega > 0, alpha >= 0, beta >= 0, alpha + gamma >= 0")
        if self.persistence >= 1.0:
            raise InvalidParameterError("persistence must be below 1 for a stationary process")
        if self.kind == "garch" and self.gamma != 0.0:
            raise InvalidParameterError("plain GARCH has no gamma")

    @property
    def persistence(self) -> float:
        """alpha + gamma/2 + beta for GARCH and GJR (symmetric errors), beta for EGARCH."""
        if self.kind == "egarch":
            return self.beta
        return self.alpha + self.gamma / 2.0 + self.beta

    @property
    def unconditional_variance(self) -> float:
        """Long-run daily variance, omega / (1 - persistence); GARCH and GJR only."""
        if self.kind == "egarch":
            raise InvalidParameterError("EGARCH has no simple closed form; simulate it")
        return self.omega / (1.0 - self.persistence)


def _errors(spec: GarchSpec, n: int, rng: np.random.Generator) -> FloatArray:
    if spec.nu is None:
        return rng.standard_normal(n)
    return rng.standard_t(spec.nu, n) * math.sqrt((spec.nu - 2.0) / spec.nu)


def simulate_garch(
    spec: GarchSpec, n: int, rng: np.random.Generator, burn: int = 1000
) -> tuple[FloatArray, FloatArray]:
    """``n`` returns and their true conditional variances, after ``burn`` discarded days."""
    if n < 1 or burn < 0:
        raise InvalidParameterError("need n >= 1 and burn >= 0")
    total = n + burn
    z = _errors(spec, total, rng)
    s2 = np.empty(total)
    r = np.empty(total)
    if spec.kind == "egarch":
        lv = spec.omega / (1.0 - spec.beta)  # the mean of ln s2, a good start
        for t in range(total):
            s2[t] = math.exp(lv)
            r[t] = math.sqrt(s2[t]) * z[t]
            lv = (
                spec.omega + spec.alpha * (abs(z[t]) - E_ABS_Z) + spec.gamma * z[t] + spec.beta * lv
            )
    else:
        s2[0] = spec.unconditional_variance
        r[0] = math.sqrt(s2[0]) * z[0]
        for t in range(1, total):
            a = spec.alpha + (spec.gamma if r[t - 1] < 0 else 0.0)
            s2[t] = spec.omega + a * r[t - 1] ** 2 + spec.beta * s2[t - 1]
            r[t] = math.sqrt(s2[t]) * z[t]
    return r[burn:], s2[burn:]


def oracle(spec: GarchSpec) -> FittedGarch:
    """A fitted model holding the true parameters: forecasts are the true conditional
    expectations, once the filter's start-up value has washed out (a few hundred days)."""
    if spec.kind == "egarch":
        omega = spec.omega + (1.0 - spec.beta) * LOG_SCALE2
    else:
        omega = spec.omega * SCALE**2
    raw = [omega, spec.alpha] + ([spec.gamma] if spec.kind != "garch" else []) + [spec.beta]
    if spec.nu is not None:
        raw.append(spec.nu)
    dist: Literal["normal", "t"] = "normal" if spec.nu is None else "t"
    return FittedGarch(Garch(spec.kind, dist), np.array(raw), float("nan"), 0)
