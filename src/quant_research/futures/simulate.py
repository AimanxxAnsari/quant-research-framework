"""A simulated futures market: Schwartz-Smith two factors, seasonality and a storage link.

Model (Schwartz and Smith 2000), log spot = short-term deviation + long-term level + season:

    ln S_t = chi_t + xi_t + s(t)
    d chi = -kappa chi dt + sigma_chi dZ_chi                (real world)
    d xi  = mu_xi dt + sigma_xi dZ_xi,     dZ_chi dZ_xi = rho dt
    risk neutral: chi drifts at -kappa chi - lambda_chi, xi at mu_xi_star = mu_xi - lambda_xi

Futures for delivery at T, tau = T - t in years (calendar days / 365):

    ln F(t, T) = exp(-kappa tau) chi_t + xi_t + A(tau) + s(T)
    A(tau) = mu_xi_star tau - (1 - exp(-kappa tau)) lambda_chi / kappa
             + 0.5 [ (1 - exp(-2 kappa tau)) sigma_chi^2 / (2 kappa) + sigma_xi^2 tau
                     + 2 (1 - exp(-kappa tau)) rho sigma_chi sigma_xi / kappa ]

The season is s(m) = amplitude cos(2 pi (m - peak_month) / 12) for delivery month m, so it sums
to zero over a year. States are simulated exactly (no discretisation error). Inventory is
linked to the short-term factor: ln I_t = ln I_bar - storage_beta chi_t + e_t, e_t iid normal,
so a high chi (tight market, backwardation) goes with low stocks, as the theory of storage says.

Units: prices in USD per unit, rates and volatilities annualised, time in years.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant_research.errors import InvalidParameterError
from quant_research.futures.calendar import business_days, listed, years_to_expiry

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SchwartzSmith:
    """Schwartz-Smith parameters (annualised). Defaults: the crude oil estimates in Schwartz and
    Smith (2000), Table 3."""

    kappa: float = 1.49
    sigma_chi: float = 0.286
    lambda_chi: float = 0.157
    mu_xi: float = -0.0125
    sigma_xi: float = 0.145
    mu_xi_star: float = 0.0115
    rho: float = 0.3

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise InvalidParameterError("kappa must be positive")
        if self.sigma_chi < 0 or self.sigma_xi < 0:
            raise InvalidParameterError("volatilities must not be negative")
        if not -1.0 <= self.rho <= 1.0:
            raise InvalidParameterError("rho must be in [-1, 1]")


@dataclass(frozen=True)
class Season:
    """Seasonal log-price shape by delivery month (zero amplitude: no season)."""

    amplitude: float = 0.0
    peak_month: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.peak_month <= 12:
            raise InvalidParameterError("peak_month must be 1 to 12")

    def __call__(self, months: FloatArray) -> FloatArray:
        m = np.asarray(months, dtype=float)
        return np.asarray(self.amplitude * np.cos(2 * np.pi * (m - self.peak_month) / 12.0))


def a_tau(p: SchwartzSmith, tau: FloatArray) -> FloatArray:
    """The deterministic part A(tau) of the log futures price."""
    t = np.asarray(tau, dtype=float)
    if np.any(t < 0):
        raise InvalidParameterError("time to expiry must not be negative")
    k = p.kappa
    e1, e2 = 1.0 - np.exp(-k * t), 1.0 - np.exp(-2.0 * k * t)
    var = (
        e2 * p.sigma_chi**2 / (2 * k)
        + p.sigma_xi**2 * t
        + 2 * e1 * p.rho * p.sigma_chi * p.sigma_xi / k
    )
    return np.asarray(p.mu_xi_star * t - e1 * p.lambda_chi / k + 0.5 * var)


def log_futures(p: SchwartzSmith, chi: FloatArray, xi: FloatArray, tau: FloatArray,
                season_t: FloatArray) -> FloatArray:  # fmt: skip
    """ln F(t, T) for states (chi, xi), time to delivery tau and season s(T)."""
    t = np.asarray(tau, dtype=float)
    out = np.exp(-p.kappa * t) * chi + xi + a_tau(p, t) + season_t
    return np.asarray(out)


def step_covariance(p: SchwartzSmith, dt: float) -> FloatArray:
    """Covariance of the exact one-step shocks to (chi, xi) over dt years."""
    k = p.kappa
    v_chi = p.sigma_chi**2 * (1 - np.exp(-2 * k * dt)) / (2 * k)
    v_xi = p.sigma_xi**2 * dt
    c = p.rho * p.sigma_chi * p.sigma_xi * (1 - np.exp(-k * dt)) / k
    return np.array([[v_chi, c], [c, v_xi]])


def simulate_states(
    p: SchwartzSmith,
    dts: FloatArray,
    chi0: float,
    xi0: float,
    rng: np.random.Generator,
    risk_neutral: bool = False,
) -> FloatArray:
    """Exact simulation of (chi, xi) at 0 and after each step of length dts[i] years.

    Returns an array of shape (len(dts) + 1, 2). Under the risk-neutral measure chi reverts to
    -lambda_chi / kappa and xi drifts at mu_xi_star.
    """
    steps = np.asarray(dts, dtype=float)
    if np.any(steps <= 0):
        raise InvalidParameterError("time steps must be positive")
    k = p.kappa
    chi_bar = -p.lambda_chi / k if risk_neutral else 0.0
    mu = p.mu_xi_star if risk_neutral else p.mu_xi
    out = np.empty((len(steps) + 1, 2))
    out[0] = chi0, xi0
    for i, dt in enumerate(steps):
        shock = rng.multivariate_normal(np.zeros(2), step_covariance(p, float(dt)))
        decay = np.exp(-k * dt)
        out[i + 1, 0] = chi_bar + (out[i, 0] - chi_bar) * decay + shock[0]
        out[i + 1, 1] = out[i, 1] + mu * dt + shock[1]
    return out


@dataclass(frozen=True)
class MarketSpec:
    """One simulated market: its contract root, model, season, storage link and dates."""

    root: str
    params: SchwartzSmith
    season: Season = Season()
    start: date = date(2010, 1, 4)
    end: date = date(2024, 12, 31)
    n_contracts: int = 12
    spot0: float = 70.0
    inventory_mean: float = 1.0
    storage_beta: float = 1.0
    inventory_noise: float = 0.05
    seed: int = 20261208


@dataclass(frozen=True)
class SimulatedMarket:
    spec: MarketSpec
    states: pd.DataFrame  # date -> chi, xi, spot, inventory
    futures: pd.DataFrame  # date, contract, delivery, last_trade, position, tau, price


CRUDE = MarketSpec("CL", SchwartzSmith())
# Illustrative, not estimated: faster mean reversion, larger short-term volatility, a winter peak.
GAS = MarketSpec(
    "NG",
    SchwartzSmith(
        kappa=2.0, sigma_chi=0.6, lambda_chi=0.1, mu_xi=0.0, sigma_xi=0.2, mu_xi_star=0.01, rho=0.1
    ),  # fmt: skip
    season=Season(amplitude=0.12, peak_month=1),
    spot0=3.0,
)


def simulate_market(spec: MarketSpec) -> SimulatedMarket:
    """Simulate the states every business day and price the nearest ``n_contracts`` contracts."""
    if spec.n_contracts < 1 or spec.spot0 <= 0:
        raise InvalidParameterError("need at least one contract and a positive starting spot")
    rng = np.random.default_rng(spec.seed)
    days = business_days(spec.start, spec.end)
    dts = np.diff(days.values).astype("timedelta64[D]").astype(float) / 365.0
    xi0 = float(np.log(spec.spot0)) - float(spec.season(np.array([spec.start.month]))[0])
    x = simulate_states(spec.params, dts, 0.0, xi0, rng)
    season_now = spec.season(np.asarray(days.month, dtype=float))
    noise = rng.normal(0.0, spec.inventory_noise, len(days))
    states = pd.DataFrame(
        {"chi": x[:, 0], "xi": x[:, 1], "spot": np.exp(x[:, 0] + x[:, 1] + season_now),
         "inventory": spec.inventory_mean * np.exp(-spec.storage_beta * x[:, 0] + noise)},
        index=days,
    )  # fmt: skip
    rows = []
    for i, d in enumerate(days):
        for pos, c in enumerate(listed(spec.root, d.date(), spec.n_contracts), start=1):
            rows.append((d, c.code, c.delivery, c.last_trade, pos, years_to_expiry(d.date(), c),
                         c.month, x[i, 0], x[i, 1]))  # fmt: skip
    f = pd.DataFrame(rows, columns=["date", "contract", "delivery", "last_trade", "position",
                                    "tau", "month", "chi", "xi"])  # fmt: skip
    season_t = spec.season(f["month"].to_numpy(dtype=float))
    lf = log_futures(spec.params, f["chi"].to_numpy(), f["xi"].to_numpy(), f["tau"].to_numpy(),
                     season_t)  # fmt: skip
    f["price"] = np.exp(lf)
    return SimulatedMarket(spec, states, f.drop(columns=["chi", "xi", "month"]))
