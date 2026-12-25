"""Stylised markets with known means and covariance, and the true value of any portfolio.

``one_factor_market`` is DeMiguel et al. (2009) in spirit: similar assets with one common
correlation, where 1/N is close to the optimum. ``stylised_market`` has two blocks, shaped
like the Pillar 10 universe but with numbers written down by hand, not estimated from any data
(no real-data statistic before the pre-registration):

* 7 "bonds" with annual volatilities rising with maturity and correlations 0.9^|i - j|.
* 9 "currencies" with equal annual volatilities and a common dollar factor that gives every
  pair the same correlation.
* No correlation between the blocks.

Monthly returns are multivariate normal and i.i.d. Every portfolio is valued with the true
parameters (its expected out-of-sample performance, as in Kan and Zhou 2007), so the loss
against the true optimum has no sampling noise of its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError
from quant_research.portfolio.covariance import check_covariance, cholesky
from quant_research.portfolio.risk import check_weights

FloatArray = npt.NDArray[np.float64]
PERIODS_PER_YEAR = 12


@dataclass(frozen=True)
class MarketSpec:
    """Annual volatilities (decimals), annual Sharpe ratios and correlation parameters."""

    bond_vols: tuple[float, ...] = (0.007, 0.017, 0.030, 0.042, 0.056, 0.068, 0.090)
    bond_sharpes: tuple[float, ...] = (0.40, 0.35, 0.30, 0.30, 0.25, 0.25, 0.20)
    bond_decay: float = 0.9  # correlation 0.9^|i - j| between bonds i and j
    fx_vol: float = 0.09
    fx_sharpes: tuple[float, ...] = (-0.20, -0.10, 0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
    fx_corr: float = 0.5  # pairwise, from a common dollar factor
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.bond_vols) != len(self.bond_sharpes):
            raise InvalidParameterError("one Sharpe ratio per bond volatility")
        if min(self.bond_vols) <= 0 or self.fx_vol <= 0:
            raise InvalidParameterError("volatilities must be positive")
        if not 0 <= self.bond_decay < 1 or not 0 <= self.fx_corr < 1:
            raise InvalidParameterError("correlation parameters must be in [0, 1)")


@dataclass(frozen=True)
class TrueMarket:
    """Monthly true means and covariance of simple returns, and asset labels."""

    mean: FloatArray
    cov: FloatArray
    names: tuple[str, ...]


def stylised_market(spec: MarketSpec | None = None) -> TrueMarket:
    """The two-block market of the module docstring, in monthly units."""
    s = spec or MarketSpec()
    nb, nf = len(s.bond_vols), len(s.fx_sharpes)
    lag = np.abs(np.subtract.outer(np.arange(nb), np.arange(nb)))
    corr = np.zeros((nb + nf, nb + nf))
    corr[:nb, :nb] = s.bond_decay**lag
    corr[nb:, nb:] = s.fx_corr
    np.fill_diagonal(corr, 1.0)
    vol_a = np.array([*s.bond_vols, *([s.fx_vol] * nf)])
    sharpe_a = np.array([*s.bond_sharpes, *s.fx_sharpes])
    vol_m = vol_a / np.sqrt(PERIODS_PER_YEAR)
    mean_m = sharpe_a * vol_a / PERIODS_PER_YEAR
    names = s.names or tuple(
        [f"bond {i + 1}" for i in range(nb)] + [f"fx {i + 1}" for i in range(nf)]
    )
    return TrueMarket(mean_m, check_covariance(np.outer(vol_m, vol_m) * corr), names)


@dataclass(frozen=True)
class OneFactorSpec:
    """Similar assets: annual volatilities 14% to 22% and annual Sharpe ratios 0.25 to 0.45,
    both evenly spaced, and one pairwise correlation (written down, not estimated)."""

    n_assets: int = 16
    vol_range: tuple[float, float] = (0.14, 0.22)
    sharpe_range: tuple[float, float] = (0.25, 0.45)
    corr: float = 0.6

    def __post_init__(self) -> None:
        if self.n_assets < 2 or min(self.vol_range) <= 0 or not 0 <= self.corr < 1:
            raise InvalidParameterError("need 2+ assets, positive vols and corr in [0, 1)")


def one_factor_market(spec: OneFactorSpec | None = None) -> TrueMarket:
    """The similar-asset market of :class:`OneFactorSpec`, in monthly units."""
    s = spec or OneFactorSpec()
    n = s.n_assets
    c = np.full((n, n), s.corr)
    np.fill_diagonal(c, 1.0)
    vol_a = np.linspace(*s.vol_range, n)
    sharpe_a = np.linspace(*s.sharpe_range, n)
    vol_m = vol_a / np.sqrt(PERIODS_PER_YEAR)
    mean_m = sharpe_a * vol_a / PERIODS_PER_YEAR
    names = tuple(f"asset {i + 1}" for i in range(n))
    return TrueMarket(mean_m, check_covariance(np.outer(vol_m, vol_m) * c), names)


def simulate_returns(market: TrueMarket, periods: int, rng: np.random.Generator) -> FloatArray:
    """``periods`` i.i.d. normal monthly returns from the true parameters."""
    if periods < 1:
        raise InvalidParameterError("periods must be positive")
    z = rng.standard_normal((periods, len(market.mean)))
    out: FloatArray = market.mean + z @ cholesky(market.cov).T
    return out


def true_sharpe(weights: npt.ArrayLike, market: TrueMarket) -> float:
    """Annualised Sharpe ratio of ``weights`` under the true parameters."""
    w = check_weights(weights, len(market.mean))
    vol = float(np.sqrt(w @ market.cov @ w))
    return float(w @ market.mean) / vol * float(np.sqrt(PERIODS_PER_YEAR))


def certainty_equivalent(weights: npt.ArrayLike, market: TrueMarket, risk_aversion: float) -> float:
    """Annualised certainty-equivalent return w' mu - gamma / 2 w' Sigma w under the true
    parameters (monthly value times 12), as a decimal."""
    if not risk_aversion > 0:
        raise InvalidParameterError("risk_aversion must be positive")
    w = check_weights(weights, len(market.mean))
    monthly = float(w @ market.mean) - 0.5 * risk_aversion * float(w @ market.cov @ w)
    return monthly * PERIODS_PER_YEAR


def turnover(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """One-way turnover between two weight vectors: half the sum of absolute differences."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return 0.5 * float(np.abs(x - y).sum())
