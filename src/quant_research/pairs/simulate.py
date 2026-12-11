"""Simulated markets for Pillar 6, with every true parameter known (ADR-0006, ADR-0025).

No public source offers reusable stock prices, so the pairs and stat-arb methods are checked here
first, where the right answer is known.

Pair (log prices, unit time step = one trading day):

    x_t    = x_{t-1} + x_sigma e_t                        random walk
    beta_t = beta_{t-1} + beta_sigma u_t                  constant when beta_sigma = 0
    s_t    = phi s_{t-1} + spread_sigma v_t,  phi = 0.5 ** (1 / half_life)
    y_t    = alpha + beta_t x_t + s_t

From ``break_at`` on the spread is a random walk (phi = 1): the pair stops being cointegrated on
a known day, so tests and rules can be judged on how fast they notice.

Factor panel (Avellaneda and Lee 2010 style): one market factor and one factor per sector. Stock
i loads on the market and on its own sector, and carries a residual level X_i:

    r_it = b_i f_mkt,t + c_i f_sector(i),t + (X_it - X_i,t-1)
    X_it = phi_i X_i,t-1 + resid_sigma w_it

so the residual return is the change in a mean-reverting level, the quantity a PCA stat-arb
strategy tries to trade. A chosen share of stocks have phi_i = 1 (no mean reversion): the
known negatives. Log prices start at ln 100.

All volatilities are per day, in log-price units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def _positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise InvalidParameterError(f"{name} must be positive and finite, got {value}")


def _non_negative(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 0):
        raise InvalidParameterError(f"{name} must be zero or positive, got {value}")


def phi_from_half_life(half_life: float) -> float:
    """AR(1) coefficient whose deviations halve every ``half_life`` steps; inf gives 1."""
    if half_life == math.inf:
        return 1.0
    _positive("half_life", half_life)
    return float(0.5 ** (1.0 / half_life))


@dataclass(frozen=True)
class PairSpec:
    """A cointegrated pair. ``break_at`` is the first day of the random-walk spread (None: no
    break)."""

    n: int = 2520
    beta: float = 1.0
    half_life: float = 10.0
    spread_sigma: float = 0.005
    x_sigma: float = 0.01
    alpha: float = 0.0
    beta_sigma: float = 0.0
    break_at: int | None = None

    def __post_init__(self) -> None:
        if self.n < 3:
            raise InvalidParameterError("n must be at least 3")
        _positive("half_life", self.half_life)
        _positive("spread_sigma", self.spread_sigma)
        _positive("x_sigma", self.x_sigma)
        _non_negative("beta_sigma", self.beta_sigma)
        if self.break_at is not None and not 0 < self.break_at < self.n:
            raise InvalidParameterError(f"break_at must be inside (0, {self.n})")


@dataclass(frozen=True)
class PairPath:
    """Simulated pair plus the truth: hedge ratio per day, spread, and whether day t is in the
    cointegrated regime."""

    y: FloatArray
    x: FloatArray
    beta: FloatArray
    spread: FloatArray
    cointegrated: npt.NDArray[np.bool_]


def simulate_pair(spec: PairSpec, rng: np.random.Generator) -> PairPath:
    """Simulate one pair exactly as in the module docstring."""
    n = spec.n
    x = np.cumsum(rng.normal(0.0, spec.x_sigma, n))
    beta = spec.beta + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, spec.beta_sigma, n - 1))])
    phi = np.full(n, phi_from_half_life(spec.half_life))
    if spec.break_at is not None:
        phi[spec.break_at :] = 1.0
    v = rng.normal(0.0, spec.spread_sigma, n)
    s = np.empty(n)
    # start in the stationary distribution so day 0 is not special
    s[0] = v[0] / math.sqrt(1.0 - phi[0] ** 2) if phi[0] < 1.0 else v[0]
    for t in range(1, n):
        s[t] = phi[t] * s[t - 1] + v[t]
    y = spec.alpha + beta * x + s
    return PairPath(y=y, x=x, beta=beta, spread=s, cointegrated=phi < 1.0)


@dataclass(frozen=True)
class PanelSpec:
    """A market-plus-sector factor panel with mean-reverting residuals.

    Loadings are drawn uniformly from ``loading_range``; half-lives uniformly from
    ``half_life_range``; ``share_random_walk`` of the stocks (rounded down) get no mean
    reversion. Stocks are assigned to sectors in turn, so sector sizes differ by at most one."""

    n_days: int = 2520
    n_stocks: int = 60
    n_sectors: int = 4
    market_sigma: float = 0.01
    market_drift: float = 0.0003
    sector_sigma: float = 0.007
    resid_sigma: float = 0.006
    loading_range: tuple[float, float] = (0.7, 1.3)
    half_life_range: tuple[float, float] = (5.0, 40.0)
    share_random_walk: float = 0.25

    def __post_init__(self) -> None:
        if self.n_days < 3:
            raise InvalidParameterError("n_days must be at least 3")
        if self.n_sectors < 1 or self.n_stocks < 2 * self.n_sectors:
            raise InvalidParameterError("need n_sectors >= 1 and at least two stocks per sector")
        for name in ("market_sigma", "sector_sigma", "resid_sigma"):
            _positive(name, getattr(self, name))
        lo, hi = self.loading_range
        if not 0 < lo <= hi:
            raise InvalidParameterError("loading_range must satisfy 0 < low <= high")
        lo, hi = self.half_life_range
        if not 0 < lo <= hi < math.inf:
            raise InvalidParameterError("half_life_range must satisfy 0 < low <= high < inf")
        if not 0.0 <= self.share_random_walk < 1.0:
            raise InvalidParameterError("share_random_walk must be in [0, 1)")


@dataclass(frozen=True)
class PanelPath:
    """Simulated panel plus the truth.

    ``log_prices`` is (n_days + 1, n_stocks) starting at ln 100; ``returns`` its first
    difference. ``factor_returns`` is (n_days, 1 + n_sectors) with the market first; ``loadings``
    is (n_stocks, 1 + n_sectors). ``residual`` is the level X, (n_days + 1, n_stocks).
    ``half_life`` is inf for the random-walk stocks."""

    log_prices: FloatArray
    returns: FloatArray
    factor_returns: FloatArray
    loadings: FloatArray
    sector: IntArray
    half_life: FloatArray
    residual: FloatArray


def _loadings(spec: PanelSpec, rng: np.random.Generator) -> tuple[FloatArray, IntArray]:
    k = 1 + spec.n_sectors
    sector = np.arange(spec.n_stocks, dtype=np.int64) % spec.n_sectors
    load = np.zeros((spec.n_stocks, k))
    load[:, 0] = rng.uniform(*spec.loading_range, spec.n_stocks)
    load[np.arange(spec.n_stocks), 1 + sector] = rng.uniform(*spec.loading_range, spec.n_stocks)
    return load, sector


def _half_lives(spec: PanelSpec, rng: np.random.Generator) -> FloatArray:
    hl = rng.uniform(*spec.half_life_range, spec.n_stocks)
    n_rw = int(spec.share_random_walk * spec.n_stocks)
    hl[rng.choice(spec.n_stocks, n_rw, replace=False)] = math.inf
    return hl


def _residual_levels(
    spec: PanelSpec, phi: FloatArray, rng: np.random.Generator
) -> FloatArray:  # fmt: skip
    w = rng.normal(0.0, spec.resid_sigma, (spec.n_days + 1, spec.n_stocks))
    x = np.empty_like(w)
    stationary = phi < 1.0
    x[0] = np.where(stationary, w[0] / np.sqrt(np.where(stationary, 1.0 - phi**2, 1.0)), 0.0)
    for t in range(1, spec.n_days + 1):
        x[t] = phi * x[t - 1] + w[t]
    return x


def simulate_panel(spec: PanelSpec, rng: np.random.Generator) -> PanelPath:
    """Simulate the factor panel exactly as in the module docstring."""
    load, sector = _loadings(spec, rng)
    half_life = _half_lives(spec, rng)
    phi = np.array([phi_from_half_life(h) for h in half_life])
    factors = np.column_stack(
        [rng.normal(spec.market_drift, spec.market_sigma, spec.n_days)]
        + [rng.normal(0.0, spec.sector_sigma, spec.n_days) for _ in range(spec.n_sectors)]
    )
    resid = _residual_levels(spec, phi, rng)
    returns = factors @ load.T + np.diff(resid, axis=0)
    log_prices = np.vstack([np.full(spec.n_stocks, math.log(100.0)),
                            math.log(100.0) + np.cumsum(returns, axis=0)])  # fmt: skip
    return PanelPath(log_prices=log_prices, returns=returns, factor_returns=factors,
                     loadings=load, sector=sector, half_life=half_life,
                     residual=resid)  # fmt: skip


@dataclass(frozen=True)
class CurveSpec:
    """A simulated yield curve: Nelson-Siegel level, slope and curvature plus OU noise per tenor.

        y_t(tau) = L_t + S_t g1(tau) + C_t g2(tau) + e_t(tau)
        g1 = (1 - exp(-lam tau)) / (lam tau),  g2 = g1 - exp(-lam tau)

    L, S and C are random walks (daily sds in percentage points); e(tau) is OU with its own
    half-life, the mispricing a butterfly trade hopes to catch. Yields in percent."""

    n_days: int = 2520
    tenors: tuple[float, ...] = (2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
    lam: float = 0.5
    start: tuple[float, float, float] = (4.0, -1.5, 0.5)
    factor_sigma: tuple[float, float, float] = (0.06, 0.04, 0.05)
    noise_sigma: float = 0.01
    noise_half_life: tuple[float, ...] = (5.0, 10.0, 5.0, 10.0, 5.0, 10.0, 5.0)

    def __post_init__(self) -> None:
        if self.n_days < 3:
            raise InvalidParameterError("n_days must be at least 3")
        if len(self.tenors) < 4 or any(t <= 0 for t in self.tenors):
            raise InvalidParameterError("need four or more positive tenors")
        if list(self.tenors) != sorted(set(self.tenors)):
            raise InvalidParameterError("tenors must be strictly increasing")
        if len(self.noise_half_life) != len(self.tenors):
            raise InvalidParameterError("one noise half-life per tenor")
        _positive("lam", self.lam)
        _positive("noise_sigma", self.noise_sigma)
        for v in (*self.factor_sigma, *self.noise_half_life):
            _positive("factor sigma or half-life", v)


@dataclass(frozen=True)
class CurvePath:
    """Yields (n_days, n_tenors) in percent, the factor paths (n_days, 3), the Nelson-Siegel
    loadings (n_tenors, 3) and the true tenor noise (n_days, n_tenors)."""

    yields: FloatArray
    factors: FloatArray
    loadings: FloatArray
    noise: FloatArray


def nelson_siegel_loadings(tenors: npt.ArrayLike, lam: float) -> FloatArray:
    """Columns: level (1), slope g1, curvature g2, for each tenor in years."""
    tau = np.asarray(tenors, dtype=float)
    g1 = (1.0 - np.exp(-lam * tau)) / (lam * tau)
    return np.column_stack([np.ones_like(tau), g1, g1 - np.exp(-lam * tau)])


def simulate_curve(spec: CurveSpec, rng: np.random.Generator) -> CurvePath:
    """Simulate the curve exactly as in :class:`CurveSpec`."""
    steps = rng.normal(0.0, 1.0, (spec.n_days, 3)) * np.asarray(spec.factor_sigma)
    steps[0] = 0.0
    factors = np.asarray(spec.start) + np.cumsum(steps, axis=0)
    load = nelson_siegel_loadings(spec.tenors, spec.lam)
    phi = np.array([phi_from_half_life(h) for h in spec.noise_half_life])
    w = rng.normal(0.0, spec.noise_sigma, (spec.n_days, len(spec.tenors)))
    e = np.empty_like(w)
    e[0] = w[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, spec.n_days):
        e[t] = phi * e[t - 1] + w[t]
    return CurvePath(yields=factors @ load.T + e, factors=factors, loadings=load, noise=e)
