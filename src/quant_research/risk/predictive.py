"""Each forecast's own predictive law, and the Acerbi-Szekely Z2 null drawn from it.

Z2 has no fixed null distribution: its p-value comes from returns simulated under the laws the
forecasts themselves assumed (Acerbi and Szekely 2014). For the location-scale forecasts here,
r_t = sigma_t z_t, so Z2 depends only on the standardised draws:

    Z2 = 1 + sum_t z_t 1[z_t < -q_t] / (T p m_t),   q_t, m_t = VaR and ES of z_t's law

and sigma_t drops out. The laws:

    NormalLaw     EWMA normal (and GARCH-N)
    StudentLaw    GARCH-t: unit-variance t with the block's fitted nu
    EmpiricalLaw  FHS: resampling the block's standardised training residuals
    EvtLaw        GARCH-EVT: the residuals below the threshold, a GPD above it (McNeil-Frey)

Historical simulation is not location-scale: each day's law is its own window of past
returns, so ``hs_z2_null`` resamples the windows directly.

VaR and ES are positive losses at ``level`` (base.py). Draws come in chunks of simulations so
a 13,000-day sample with 4,000 simulations stays within a few hundred MB.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.risk.base import FloatArray, RiskModelError, check_level
from quant_research.risk.closed_form import normal_es, normal_var, sample_var_es, t_es, t_var
from quant_research.risk.evt import GpdTail, fit_gpd_tail

CHUNK = 200  # simulations drawn at once


class Law(Protocol):
    """A unit-scale innovation law with its VaR and ES (positive, at ``level``)."""

    def sample(self, rng: np.random.Generator, shape: tuple[int, int]) -> FloatArray: ...

    def var_es(self, level: float) -> tuple[float, float]: ...


@dataclass(frozen=True)
class NormalLaw:
    """Standard normal innovations."""

    def sample(self, rng: np.random.Generator, shape: tuple[int, int]) -> FloatArray:
        return rng.standard_normal(shape)

    def var_es(self, level: float) -> tuple[float, float]:
        return normal_var(level), normal_es(level)


@dataclass(frozen=True)
class StudentLaw:
    """Student t with ``nu`` > 2 degrees of freedom, scaled to unit variance."""

    nu: float

    def __post_init__(self) -> None:
        if not (self.nu > 2.0 and math.isfinite(self.nu)):
            raise InvalidParameterError("nu must be finite and above 2")

    def sample(self, rng: np.random.Generator, shape: tuple[int, int]) -> FloatArray:
        return rng.standard_t(self.nu, shape) * math.sqrt((self.nu - 2.0) / self.nu)

    def var_es(self, level: float) -> tuple[float, float]:
        return t_var(level, self.nu), t_es(level, self.nu)


@dataclass(frozen=True)
class EmpiricalLaw:
    """Equal-weight resampling of standardised residuals (filtered historical simulation)."""

    z: FloatArray

    def __post_init__(self) -> None:
        if self.z.ndim != 1 or self.z.size < 100 or not np.isfinite(self.z).all():
            raise InvalidParameterError("need at least 100 finite residuals")

    def sample(self, rng: np.random.Generator, shape: tuple[int, int]) -> FloatArray:
        return np.asarray(self.z[rng.integers(0, self.z.size, size=shape)])

    def var_es(self, level: float) -> tuple[float, float]:
        return sample_var_es(self.z, level)


@dataclass(frozen=True)
class EvtLaw:
    """Residuals resampled, with every loss beyond the GPD threshold replaced by the threshold
    plus a GPD draw. The tail probability is n_exceed / n, as in the fitted ``GpdTail``."""

    z: FloatArray
    tail_share: float = 0.10
    tail: GpdTail = field(init=False)

    def __post_init__(self) -> None:
        EmpiricalLaw(self.z)  # same checks on the residuals
        object.__setattr__(self, "tail", fit_gpd_tail(-self.z, self.tail_share))
        if self.tail.xi >= 1.0:
            raise RiskModelError("GPD shape at or above 1: the tail has no finite mean")

    def sample(self, rng: np.random.Generator, shape: tuple[int, int]) -> FloatArray:
        loss = -self.z[rng.integers(0, self.z.size, size=shape)]
        beyond = loss > self.tail.threshold
        u = rng.random(int(beyond.sum()))
        xi, beta = self.tail.xi, self.tail.beta
        # GPD quantile; xi near 0 is the exponential limit
        excess = (
            -beta * np.log1p(-u) if abs(xi) < 1e-9 else beta / xi * np.expm1(-xi * np.log1p(-u))
        )
        loss[beyond] = self.tail.threshold + excess
        return np.asarray(-loss)

    def var_es(self, level: float) -> tuple[float, float]:
        return self.tail.var(level), self.tail.es(level)


@dataclass(frozen=True)
class LawBlock:
    """Days ``lo .. hi - 1`` (positions in the evaluation sample) all follow ``law``."""

    lo: int
    hi: int
    law: Law


def _check_blocks(blocks: Sequence[LawBlock], n: int) -> None:
    pos = 0
    for b in blocks:
        if b.lo != pos or b.hi <= b.lo:
            raise MisalignedDataError("blocks must be contiguous, non-empty and start at day 0")
        pos = b.hi
    if pos != n:
        raise MisalignedDataError(f"blocks cover {pos} days, expected {n}")


def z2_null_blocks(
    blocks: Sequence[LawBlock], level: float, sims: int, rng: np.random.Generator
) -> FloatArray:
    """``sims`` Z2 values under the blocks' laws. The blocks tile the evaluation sample."""
    p = 1.0 - check_level(level)
    if not blocks:
        raise MisalignedDataError("no blocks")
    n = blocks[-1].hi
    _check_blocks(blocks, n)
    if sims < 100:
        raise InvalidParameterError("need at least 100 simulations")
    multiples = [b.law.var_es(level) for b in blocks]
    out = np.empty(sims)
    for lo in range(0, sims, CHUNK):
        k = min(CHUNK, sims - lo)
        total = np.zeros(k)
        for b, (q, m) in zip(blocks, multiples, strict=True):
            z = b.law.sample(rng, (k, b.hi - b.lo))
            total += np.sum(z * (z < -q), axis=1) / m
        out[lo : lo + k] = total / (n * p) + 1.0
    return out


def hs_z2_null(
    returns: npt.ArrayLike,
    window: int,
    targets: npt.ArrayLike,
    var: npt.ArrayLike,
    es: npt.ArrayLike,
    level: float,
    sims: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Z2 null for historical simulation: target day t's draw comes from returns
    t - window .. t - 1. ``targets`` are positions in ``returns``; ``var`` and ``es`` are the
    HS forecasts for those days at ``level``."""
    r = np.asarray(returns, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)
    v, e = np.asarray(var, dtype=np.float64), np.asarray(es, dtype=np.float64)
    p = 1.0 - check_level(level)
    if t.ndim != 1 or v.shape != t.shape or e.shape != t.shape:
        raise MisalignedDataError("targets, var and es must be one-dimensional and aligned")
    if t.size == 0 or t.min() < window or t.max() >= r.size:
        raise MisalignedDataError("every target needs a full window inside the returns")
    if sims < 100:
        raise InvalidParameterError("need at least 100 simulations")
    w = sliding_window_view(r, window)[t - window]  # (days, window), the window before each day
    out = np.empty(sims)
    rows = np.arange(t.size)[None, :]
    for lo in range(0, sims, CHUNK):
        k = min(CHUNK, sims - lo)
        d = w[rows, rng.integers(0, window, size=(k, t.size))]
        out[lo : lo + k] = np.sum(d * (d < -v) / e, axis=1) / (t.size * p) + 1.0
    return out
