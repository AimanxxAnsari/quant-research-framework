"""One-day VaR and ES forecasters behind the ``RiskMeasure`` interface (conventions in base.py).

    HistoricalSimulation   empirical quantile and tail mean of the last ``window`` returns
    EwmaNormal             RiskMetrics: EWMA volatility (lambda 0.94) times normal multiples
    GarchParametric        GARCH volatility times the fitted innovation law (t by default)
    FilteredHistorical     GARCH volatility times the empirical quantiles of the standardised
                           residuals (Barone-Adesi, Giannopoulos and Vosper 1999)
    GarchEvt               GARCH volatility times a GPD tail fitted to the standardised
                           residuals (McNeil and Frey 2000)
    MonteCarloGarch        GARCH volatility times quantiles of simulated innovations; a check
                           on the parametric numbers here, and the engine for books (Pillar 9.3)

The four GARCH measures share one schedule: refit every ``refit_every`` days on all returns
so far (or the last ``window``), parameters and innovation quantiles frozen in between. A
refit that fails keeps the previous fit, logs a warning and is recorded in ``refits``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from quant_research.errors import InvalidParameterError
from quant_research.risk.base import (
    ES_LEVEL,
    REFIT_EVERY,
    VAR_LEVEL,
    FloatArray,
    RefitRecord,
    RiskForecast,
    RiskModelError,
    prepare,
)
from quant_research.risk.closed_form import (
    normal_es,
    normal_var,
    sample_var_es,
    sample_var_es_levels,
    t_es,
    t_var,
)
from quant_research.risk.evt import MIN_EXCEEDANCES, fit_gpd_tail
from quant_research.vol.base import VolatilityEstimationError
from quant_research.vol.garch import FittedGarch, Garch

log = logging.getLogger(__name__)

LEVELS = (VAR_LEVEL, ES_LEVEL)


def _from_multiples(
    start: int, sigma: FloatArray, mult: FloatArray, refits: Sequence[RefitRecord] = ()
) -> RiskForecast:
    """Scale per-day (var99, var975, es975) multiples, shape (days, 3), by sigma."""
    out = sigma[:, None] * mult
    return RiskForecast(start, out[:, 0], out[:, 1], out[:, 2], tuple(refits))


@dataclass(frozen=True)
class HistoricalSimulation:
    """Empirical VaR and ES of the previous ``window`` returns (equal weights)."""

    window: int = 250

    def __post_init__(self) -> None:
        if self.window < 50:
            raise InvalidParameterError("window must be at least 50 returns")

    @property
    def name(self) -> str:
        return f"HS-{self.window}"

    @property
    def min_obs(self) -> int:
        return self.window

    def forecast(self, returns: FloatArray, start: int) -> RiskForecast:
        x = prepare(returns, start, self.min_obs)
        rows = [sample_var_es_levels(x[t - self.window : t], LEVELS) for t in range(start, x.size)]
        m = np.array(rows)  # (days, levels, (var, es))
        return RiskForecast(start, m[:, 0, 0], m[:, 1, 0], m[:, 1, 1])


@dataclass(frozen=True)
class EwmaNormal:
    """RiskMetrics. The variance starts at the sample variance of the first ``init`` returns
    and then follows s2 <- lam s2 + (1 - lam) r2; same recursion as ``var.ewma_normal_var``."""

    lam: float = 0.94
    init: int = 250

    def __post_init__(self) -> None:
        if not 0.0 < self.lam < 1.0:
            raise InvalidParameterError("lam must be in (0, 1)")
        if self.init < 2:
            raise InvalidParameterError("init must be at least 2")

    @property
    def name(self) -> str:
        return f"EWMA-N {self.lam:g}"

    @property
    def min_obs(self) -> int:
        return self.init

    def forecast(self, returns: FloatArray, start: int) -> RiskForecast:
        x = prepare(returns, start, self.min_obs)
        s2 = float(np.var(x[: self.init], ddof=1))
        sigma = np.empty(x.size - start)
        for t in range(self.init, x.size):
            if t >= start:
                sigma[t - start] = math.sqrt(s2)
            s2 = self.lam * s2 + (1.0 - self.lam) * x[t] ** 2
        mult = np.array([normal_var(VAR_LEVEL), normal_var(ES_LEVEL), normal_es(ES_LEVEL)])
        return _from_multiples(start, sigma, np.broadcast_to(mult, (sigma.size, 3)))


# ------------------------------------------------------------------ GARCH-filtered measures

Multiples = Callable[[FittedGarch, FloatArray], FloatArray]


def standardised_residuals(fitted: FittedGarch, train: FloatArray) -> FloatArray:
    """In-sample z_s = r_s / sigma_s for s = 1 .. len - 1, sigma from the fitted filter.

    Row i of ``forecast(train, 0, (1,))`` is the variance of day i + 1, so day s uses row
    s - 1. Day 0 has no forecast and is dropped."""
    v = fitted.forecast(train, 0, (1,))[:, 0]
    return np.asarray(train[1:] / np.sqrt(v[:-1]), dtype=np.float64)


@dataclass(frozen=True)
class _Block:
    lo: int
    hi: int
    fitted: FittedGarch | None
    mult: FloatArray | None
    z: FloatArray | None
    record: RefitRecord


@dataclass(frozen=True)
class BlockLaw:
    """The fit behind forecast rows ``lo .. hi - 1`` (row indices of the ``RiskForecast``):
    the GARCH model in force and the standardised residuals of its training sample. These
    define each day's predictive law, which the Z2 null needs (Pillar 9.5)."""

    lo: int
    hi: int
    fitted: FittedGarch
    residuals: FloatArray


def _fit_block(garch: Garch, train: FloatArray, lo: int, multiples: Multiples) -> _Block:
    """Fit on ``train`` and compute the innovation multiples; on failure return an empty block."""
    try:
        fitted = garch.fit(train)
        z = standardised_residuals(fitted, train)
        mult = multiples(fitted, z)
    except (VolatilityEstimationError, RiskModelError) as err:
        log.warning("refit for day %d failed (%s); keeping the previous fit", lo, err)
        return _Block(lo, lo, None, None, None, RefitRecord(lo, train.size, True, str(err)))
    return _Block(lo, lo, fitted, mult, z, RefitRecord(lo, train.size, False))


def garch_forecast_with_laws(
    garch: Garch,
    x: FloatArray,
    start: int,
    multiples: Multiples,
    refit_every: int,
    window: int | None,
) -> tuple[RiskForecast, tuple[BlockLaw, ...]]:
    """Shared driver: refit on schedule, scale each block's multiples by GARCH sigma. Also
    returns the law behind each block of rows that has a forecast."""
    sigma = np.full(x.size - start, np.nan)
    mult = np.full((x.size - start, 3), np.nan)
    records: list[RefitRecord] = []
    laws: list[BlockLaw] = []
    fitted: FittedGarch | None = None
    cur: FloatArray | None = None
    z: FloatArray | None = None
    for lo in range(start, x.size, refit_every):
        hi = min(lo + refit_every, x.size)
        train = x[:lo] if window is None else x[max(0, lo - window) : lo]
        block = _fit_block(garch, train, lo, multiples)
        records.append(block.record)
        if block.fitted is not None:
            fitted, cur, z = block.fitted, block.mult, block.z
        if fitted is None or cur is None or z is None:
            continue
        # origins lo - 1 .. hi - 2 give the variance of days lo .. hi - 1
        sigma[lo - start : hi - start] = np.sqrt(fitted.forecast(x[: hi - 1], lo - 1, (1,))[:, 0])
        mult[lo - start : hi - start] = cur
        laws.append(BlockLaw(lo - start, hi - start, fitted, z))
    return _from_multiples(start, sigma, mult, records), tuple(laws)


def garch_forecast(
    garch: Garch,
    x: FloatArray,
    start: int,
    multiples: Multiples,
    refit_every: int,
    window: int | None,
) -> RiskForecast:
    """Shared driver without the block laws (see ``garch_forecast_with_laws``)."""
    return garch_forecast_with_laws(garch, x, start, multiples, refit_every, window)[0]


def _parametric(fitted: FittedGarch, _z: FloatArray) -> FloatArray:
    if fitted.model.dist == "t":
        nu = fitted.params["nu"]
        return np.array([t_var(VAR_LEVEL, nu), t_var(ES_LEVEL, nu), t_es(ES_LEVEL, nu)])
    return np.array([normal_var(VAR_LEVEL), normal_var(ES_LEVEL), normal_es(ES_LEVEL)])


def _fhs(_fitted: FittedGarch, z: FloatArray) -> FloatArray:
    v99, _ = sample_var_es(z, VAR_LEVEL)
    v975, e975 = sample_var_es(z, ES_LEVEL)
    return np.array([v99, v975, e975])


@dataclass(frozen=True)
class _GarchMeasure:
    garch: Garch = field(default_factory=lambda: Garch("garch", "t"))
    refit_every: int = REFIT_EVERY
    window: int | None = None

    def __post_init__(self) -> None:
        if self.refit_every < 1:
            raise InvalidParameterError("refit_every must be positive")
        if self.window is not None and self.window < self.min_obs:
            raise InvalidParameterError(f"window must be at least {self.min_obs}")

    @property
    def min_obs(self) -> int:
        return self.garch.min_obs

    def _multiples(self, fitted: FittedGarch, z: FloatArray) -> FloatArray:
        raise NotImplementedError

    def forecast(self, returns: FloatArray, start: int) -> RiskForecast:
        return self.forecast_with_laws(returns, start)[0]

    def forecast_with_laws(
        self, returns: FloatArray, start: int
    ) -> tuple[RiskForecast, tuple[BlockLaw, ...]]:
        """The forecast and the fitted law behind each block of rows."""
        x = prepare(returns, start, self.min_obs)
        return garch_forecast_with_laws(
            self.garch, x, start, self._multiples, self.refit_every, self.window
        )


@dataclass(frozen=True)
class GarchParametric(_GarchMeasure):
    """GARCH volatility times the quantiles of the fitted innovation law (normal or t)."""

    @property
    def name(self) -> str:
        return self.garch.name

    def _multiples(self, fitted: FittedGarch, z: FloatArray) -> FloatArray:
        return _parametric(fitted, z)


@dataclass(frozen=True)
class FilteredHistorical(_GarchMeasure):
    """Filtered historical simulation: empirical quantiles of the training residuals."""

    @property
    def name(self) -> str:
        return f"FHS ({self.garch.name})"

    def _multiples(self, fitted: FittedGarch, z: FloatArray) -> FloatArray:
        return _fhs(fitted, z)


@dataclass(frozen=True)
class GarchEvt(_GarchMeasure):
    """GPD tail on the largest ``tail_share`` of the standardised losses (McNeil-Frey used
    the top 100 of 1,000, so 10%)."""

    tail_share: float = 0.10

    def __post_init__(self) -> None:
        if not 0.0 < self.tail_share < 0.5:
            raise InvalidParameterError("tail_share must be in (0, 0.5)")
        if 1.0 - VAR_LEVEL >= self.tail_share:
            raise InvalidParameterError("the 99% level must fall inside the fitted tail")
        super().__post_init__()

    @property
    def name(self) -> str:
        return f"EVT ({self.garch.name})"

    @property
    def min_obs(self) -> int:
        return max(self.garch.min_obs, math.ceil(MIN_EXCEEDANCES / self.tail_share) + 2)

    def _multiples(self, fitted: FittedGarch, z: FloatArray) -> FloatArray:
        tail = fit_gpd_tail(-z, self.tail_share)
        return np.array([tail.var(VAR_LEVEL), tail.var(ES_LEVEL), tail.es(ES_LEVEL)])


@dataclass(frozen=True)
class MonteCarloGarch(_GarchMeasure):
    """GARCH volatility times sample quantiles of ``simulations`` innovations drawn from the
    fitted law with a fixed seed. Agrees with ``GarchParametric`` up to simulation error."""

    simulations: int = 200_000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.simulations < 1000:
            raise InvalidParameterError("simulations must be at least 1000")
        super().__post_init__()

    @property
    def name(self) -> str:
        return f"MC ({self.garch.name})"

    def _multiples(self, fitted: FittedGarch, z: FloatArray) -> FloatArray:
        rng = np.random.default_rng(self.seed)
        if fitted.model.dist == "t":
            nu = fitted.params["nu"]
            draws = rng.standard_t(nu, self.simulations) * math.sqrt((nu - 2.0) / nu)
        else:
            draws = rng.standard_normal(self.simulations)
        return _fhs(fitted, draws)
