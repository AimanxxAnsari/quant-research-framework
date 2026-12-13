"""Simulated markets with known answers for Pillar 7 (ADR-0006).

* **Carry market**, one step per month: each currency's interest differential over USD
  (percent per annum) follows an AR(1) around its own mean. The log USD price of the currency
  moves by ``b`` times the forward premium, plus a common dollar shock and its own shock::

      d_{i,t} = mu_i + phi (d_{i,t-1} - mu_i) + s_d e_{i,t}
      dq_{i,t+1} = b fp_{i,t} + s_usd u_{t+1} + s_i v_{i,t+1},   fp_{i,t} = -d_{i,t} tau_t / 100

  so the excess return of holding the currency is ``(1 - b) d_{i,t} tau_t / 100`` plus noise:
  ``b = 1`` is uncovered interest parity (no carry premium), ``b = 0`` keeps all of it.
* **Trend market**, one step per trading day: each asset's daily return is its slowly
  moving drift plus noise; the drift is an AR(1) with a given half-life. With no drift
  variance there is nothing for momentum to find.
* **Static curve**: zero-coupon yields from Nelson-Siegel loadings that do not move, so carry
  and roll-down are the whole return.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_research.errors import InvalidParameterError
from quant_research.pairs.simulate import nelson_siegel_loadings
from quant_research.trend.carry import year_fractions
from quant_research.trend.momentum import TRADING_DAYS


@dataclass(frozen=True)
class CarrySpec:
    n_currencies: int = 9
    months: int = 600
    slope: float = 0.0  # b: 1 is uncovered interest parity
    mean_diffs: tuple[float, ...] = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)  # % p.a.
    phi: float = 0.97  # monthly persistence of differentials
    diff_sd: float = 0.3  # monthly shock to differentials, % p.a.
    dollar_vol: float = 0.02  # monthly common shock to log prices
    own_vol: float = 0.025  # monthly own shock

    def __post_init__(self) -> None:
        if len(self.mean_diffs) != self.n_currencies:
            raise InvalidParameterError("mean_diffs must have one value per currency")
        if not 0 <= self.phi < 1:
            raise InvalidParameterError(f"phi must be in [0, 1), got {self.phi}")
        if min(self.diff_sd, self.dollar_vol, self.own_vol) < 0 or self.months < 24:
            raise InvalidParameterError("volatilities must be >= 0 and months >= 24")


@dataclass(frozen=True)
class CarryPath:
    differentials: pd.DataFrame  # % p.a., at each month end
    log_price: pd.DataFrame  # log USD price of each currency, at each month end
    year_fraction: pd.Series  # to the next month end


def simulate_carry(spec: CarrySpec, rng: np.random.Generator) -> CarryPath:
    dates = pd.date_range("1975-01-31", periods=spec.months, freq="ME")
    tau = year_fractions(pd.DatetimeIndex(dates)).fillna(31 / 365).to_numpy()
    mu = np.asarray(spec.mean_diffs, dtype=float)
    n, t = spec.n_currencies, spec.months
    d = np.empty((t, n))
    sd0 = spec.diff_sd / np.sqrt(1 - spec.phi**2)
    d[0] = mu + sd0 * rng.standard_normal(n)
    for k in range(1, t):
        d[k] = mu + spec.phi * (d[k - 1] - mu) + spec.diff_sd * rng.standard_normal(n)
    fp = -d * tau[:, None] / 100.0
    shocks = spec.dollar_vol * rng.standard_normal((t, 1)) + spec.own_vol * rng.standard_normal(
        (t, n)
    )
    dq = np.zeros((t, n))
    dq[1:] = spec.slope * fp[:-1] + shocks[1:]
    cols = [f"C{i}" for i in range(n)]
    return CarryPath(pd.DataFrame(d, index=dates, columns=cols),
                     pd.DataFrame(np.cumsum(dq, axis=0), index=dates, columns=cols),
                     pd.Series(tau, index=dates))  # fmt: skip


@dataclass(frozen=True)
class TrendSpec:
    n_assets: int = 16
    days: int = 261 * 30
    vol: float = 0.10  # annual volatility of daily returns
    drift_sd: float = 0.0  # annual standard deviation of the drift (0: no trends)
    half_life: float = 250.0  # days

    def __post_init__(self) -> None:
        if self.n_assets < 1 or self.days < 300:
            raise InvalidParameterError("need at least one asset and 300 days")
        if self.vol <= 0 or self.drift_sd < 0 or self.half_life <= 0:
            raise InvalidParameterError("vol > 0, drift_sd >= 0 and half_life > 0 required")


def simulate_trend(spec: TrendSpec, rng: np.random.Generator) -> pd.DataFrame:
    """Daily returns (simple, as fractions), business days from 1990."""
    phi = 0.5 ** (1.0 / spec.half_life)
    n, t = spec.n_assets, spec.days
    drift = np.empty((t, n))
    drift[0] = spec.drift_sd * rng.standard_normal(n)
    step = spec.drift_sd * np.sqrt(1 - phi**2)
    for k in range(1, t):
        drift[k] = phi * drift[k - 1] + step * rng.standard_normal(n)
    noise = spec.vol / np.sqrt(TRADING_DAYS) * rng.standard_normal((t, n))
    ret = np.zeros((t, n))
    ret[1:] = drift[:-1] / TRADING_DAYS + noise[1:]
    dates = pd.bdate_range("1990-01-01", periods=t)
    return pd.DataFrame(ret, index=dates, columns=[f"A{i}" for i in range(n)])


def static_zero_curve(maturities: tuple[float, ...], dates: pd.DatetimeIndex,
                      level: float = 0.04, slope: float = -0.02, curvature: float = 0.01,
                      lam: float = 0.6) -> pd.DataFrame:  # fmt: skip
    """Continuously compounded zero yields (decimal) from fixed Nelson-Siegel factors, the
    same on every date."""
    loads = nelson_siegel_loadings(np.asarray(maturities, dtype=float), lam)
    y = loads @ np.array([level, slope, curvature])
    return pd.DataFrame(np.tile(y, (len(dates), 1)), index=dates, columns=list(maturities))
