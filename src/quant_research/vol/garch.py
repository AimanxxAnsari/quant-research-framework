"""GARCH(1,1), GJR-GARCH(1,1,1) and EGARCH(1,1,1) with normal or Student-t errors.

All three use a zero mean (daily FX and Treasury returns have means far below their noise) and
the parameterisation of the ``arch`` package, with r_t = sigma_t z_t:

    GARCH   s2_t = omega + alpha r2_{t-1} + beta s2_{t-1}
    GJR     s2_t = omega + (alpha + gamma 1[r_{t-1} < 0]) r2_{t-1} + beta s2_{t-1}
    EGARCH  ln s2_t = omega + alpha (|z_{t-1}| - sqrt(2/pi)) + gamma z_{t-1} + beta ln s2_{t-1}

Estimation runs on returns in percent, where the optimiser behaves well (ADR-0061), and the
reported ``omega`` is converted back to decimal returns. ``nu`` is the Student-t degrees of
freedom (errors scaled to unit variance).

Forecasts: GARCH and GJR use the closed-form multi-step recursion. EGARCH has no closed form
beyond one day, so it is simulated with one fixed matrix of innovations per fitted model,
shared by every origin (common random numbers, with antithetic pairs). That keeps each row
a function of data up to its origin only, and identical however the sample is cut.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from arch import arch_model

from quant_research.errors import InvalidParameterError
from quant_research.vol.base import (
    FloatArray,
    VolatilityEstimationError,
    check_horizons,
    check_returns,
    check_start,
    cumulate,
)

GarchKind = Literal["garch", "gjr", "egarch"]
Dist = Literal["normal", "t"]

SCALE = 100.0  # estimate on percent returns
LOG_SCALE2 = math.log(SCALE**2)
E_ABS_Z = math.sqrt(2.0 / math.pi)  # arch uses the normal value of E|z| for every error law
CHUNK = 512  # origins simulated at once, to bound memory
BOUNDARY_FLAG = 8  # SLSQP "positive directional derivative in line search"
BOUNDARY_PERSISTENCE = 0.999


def _arch_spec(returns_pct: FloatArray, kind: GarchKind, dist: Dist) -> Any:
    # the fixed-parameter results arch returns are loosely typed, so the model is kept as Any
    vol: Literal["garch", "egarch"] = "egarch" if kind == "egarch" else "garch"
    o = 0 if kind == "garch" else 1
    return arch_model(returns_pct, mean="zero", vol=vol, p=1, o=o, q=1, dist=dist, rescale=False)


@dataclass(frozen=True)
class Garch:
    """One member of the GARCH family. ``simulations`` and ``seed`` only matter for EGARCH.

    ``accept_boundary`` (off by default, as registered) treats an optimiser stop with flag 8
    as a valid fit when persistence is at least ``BOUNDARY_PERSISTENCE``: the likelihood then
    peaks on the stationarity bound (integrated GARCH), which is an answer, not a failure.
    Used only for the Pillar 11 sensitivity run (pre-registration deviation of 2026-12-13).
    """

    kind: GarchKind = "garch"
    dist: Dist = "t"
    simulations: int = 2000
    seed: int = 0
    min_obs: int = 250
    accept_boundary: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("garch", "gjr", "egarch"):
            raise InvalidParameterError(f"unknown GARCH kind {self.kind!r}")
        if self.dist not in ("normal", "t"):
            raise InvalidParameterError(f"unknown error distribution {self.dist!r}")
        if self.simulations < 2 or self.simulations % 2:
            raise InvalidParameterError("simulations must be an even number of at least 2")

    @property
    def name(self) -> str:
        return f"{self.kind.upper()}-{'t' if self.dist == 't' else 'N'}"

    def fit(self, returns: FloatArray) -> FittedGarch:
        """Quasi-maximum likelihood on the training returns (zero mean)."""
        x = check_returns(returns, self.min_obs)
        res = _arch_spec(x * SCALE, self.kind, self.dist).fit(disp="off", show_warning=False)
        raw = np.asarray(res.params, dtype=np.float64)
        fitted = FittedGarch(self, raw, float(res.loglikelihood), x.size)
        flag = int(res.convergence_flag)
        on_bound = flag == BOUNDARY_FLAG and fitted.persistence >= BOUNDARY_PERSISTENCE
        if flag != 0 and not (self.accept_boundary and on_bound):
            raise VolatilityEstimationError(
                f"{self.name} did not converge on {x.size} returns (optimiser flag {flag})"
            )
        return fitted


@dataclass(frozen=True)
class FittedGarch:
    """A fitted GARCH-family model. ``raw_params`` are arch's, on percent returns."""

    model: Garch
    raw_params: FloatArray
    loglik: float
    nobs: int
    _names: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        names = ["omega", "alpha"]
        if self.model.kind != "garch":
            names.append("gamma")
        names.append("beta")
        if self.model.dist == "t":
            names.append("nu")
        if len(names) != self.raw_params.size:
            raise InvalidParameterError(
                f"expected {len(names)} parameters, got {self.raw_params.size}"
            )
        object.__setattr__(self, "_names", tuple(names))

    @property
    def params(self) -> Mapping[str, float]:
        """Parameters for decimal daily log returns (omega rescaled from the percent fit)."""
        p = dict(zip(self._names, (float(v) for v in self.raw_params), strict=True))
        if self.model.kind == "egarch":
            p["omega"] -= (1.0 - p["beta"]) * LOG_SCALE2
        else:
            p["omega"] /= SCALE**2
        return p

    @property
    def persistence(self) -> float:
        """How slowly shocks to variance die out (alpha + gamma/2 + beta, or beta for EGARCH)."""
        p = self.params
        if self.model.kind == "egarch":
            return p["beta"]
        return p["alpha"] + p.get("gamma", 0.0) / 2.0 + p["beta"]

    def forecast(self, returns: FloatArray, start: int, horizons: Sequence[int]) -> FloatArray:
        """Cumulative variance over each horizon from every origin start .. len - 1."""
        x = check_returns(returns, 1)
        check_start(x, start)
        hs = check_horizons(horizons)
        fixed = _arch_spec(x * SCALE, self.model.kind, self.model.dist).fix(self.raw_params)
        if self.model.kind != "egarch" or hs[-1] == 1:
            f = fixed.forecast(horizon=hs[-1], start=start, reindex=False, method="analytic")
            return cumulate(np.asarray(f.variance, dtype=np.float64) / SCALE**2, hs)
        f1 = fixed.forecast(horizon=1, start=start, reindex=False, method="analytic")
        next_var = np.asarray(f1.variance, dtype=np.float64)[:, 0]
        return cumulate(self._egarch_paths(next_var, hs[-1]) / SCALE**2, hs)

    def _innovations(self, steps: int) -> FloatArray:
        """Fixed antithetic draws of unit-variance errors, shape (simulations, steps)."""
        rng = np.random.default_rng(self.model.seed)
        half = self.model.simulations // 2
        if self.model.dist == "t":
            nu = float(self.raw_params[-1])
            z = rng.standard_t(nu, (half, steps)) * math.sqrt((nu - 2.0) / nu)
        else:
            z = rng.standard_normal((half, steps))
        return np.concatenate([z, -z])

    def _egarch_paths(self, next_var: FloatArray, max_h: int) -> FloatArray:
        """Mean simulated variance for days 1 .. max_h, given each origin's day-1 variance."""
        omega, alpha, gamma, beta = (float(v) for v in self.raw_params[:4])
        z = self._innovations(max_h - 1)
        shock = alpha * (np.abs(z) - E_ABS_Z) + gamma * z  # (sims, steps)
        out = np.empty((next_var.size, max_h))
        out[:, 0] = next_var
        for lo in range(0, next_var.size, CHUNK):
            lv = np.log(next_var[lo : lo + CHUNK])[:, None] + np.zeros(z.shape[0])
            for k in range(1, max_h):
                lv = omega + shock[:, k - 1] + beta * lv
                out[lo : lo + CHUNK, k] = np.exp(lv).mean(axis=1)
        return out
