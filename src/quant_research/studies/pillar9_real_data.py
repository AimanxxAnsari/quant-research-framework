"""Pillar 9 real-data study: registered constants, the 18 portfolios and the data they need.

Everything here is fixed by docs/projects/pillar-9/PREREGISTRATION.md (sections 2 to 4). The
loader computes no statistic; the study driver refuses to run before the tag exists.

Details the pre-registration left open, fixed here before any real-data run:

* **Book calendar.** The FX fixings and the Treasury indices trade on slightly different days.
  The equal-risk book uses only dates on which all 16 series have a price, and each series'
  return between two such dates is the sum of its own log returns in between (a missing day
  spans the gap, as for single series). Nothing is forward filled.
* **Equal-risk refits.** On the first common date of each month the weights come from the
  covariance of the previous 756 common-calendar log returns (the returns up to the day
  before), and they apply from that day's return until the next refit.
* **Trend book start.** Pillar 7's net asset value is all cash until its first decision with
  positions; the book's returns start the day after that decision is filled, as Pillar 7's
  monthly returns did. The 30-year index is part of the book, so the 2002-2006 constructed
  30-year window is dropped from its backtests too.
* **Curve.** The 30-year yield is blanked inside the constructed window, and a yield change
  is only taken between consecutive dates on which all seven tenors exist.
* **Seeds.** One seed per portfolio and run, from ``SEED`` (simulated DQ and Z2 nulls).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant_research.backtest import weights_engine
from quant_research.backtest.config import load_config
from quant_research.backtest.trial_log import data_through
from quant_research.data import access
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError, EmptySeriesError, MisalignedDataError
from quant_research.risk.portfolio import book_returns, equal_risk_weights
from quant_research.studies import pillar11_real_data as d11
from quant_research.studies.pillar7_bonds import INDICES
from quant_research.studies.pillar7_common import HISTORY_END, LAST_DECISION, decisions_for
from quant_research.studies.pillar7_fx import fx_market
from quant_research.trend.evaluate import fill_dates
from quant_research.trend.strategies import TrendPortfolio

TAG = "pillar9-preregistration"
SEED = 90_500
MIN_TRAIN = 1000  # first refit and first forecast after this many returns
HS_WINDOW = 250
ERC_WINDOW = 756  # three years of daily returns
DQ_SIMS = 10_000
Z2_SIMS = 4_000
TEN_DAY = 10
TEN_DAY_SIMS = 20_000
COPULA_SIMS = 1_000_000
SHOCK_SIZE = 3.0
PLAUSIBILITY = 0.99
ALPHA = 0.05
HOLDOUT_START = pd.Timestamp("2027-01-01")  # Pillar 7's sealed forward holdout

SERIES: tuple[str, ...] = d11.SERIES
ERC = "Equal-risk book"
TREND = "Trend book"
PORTFOLIOS: tuple[str, ...] = (*SERIES, ERC, TREND)
HOLDS_30Y = frozenset({d11.BOND_LABEL[30], ERC, TREND})
CONSTRUCTED_30Y = d11.CONSTRUCTED_30Y
MATURITIES = d11.MATURITIES
YIELD_ID = d11.YIELD_ID


@dataclass(frozen=True)
class RiskData:
    """Inputs of the whole study.

    returns: daily log returns of each of the 18 portfolios (decimal, own calendar).
    panel: the 16 series on their common calendar (log returns).
    erc_weights: equal-risk weights by refit date (rows) and series (columns).
    yields: the seven constant-maturity yields in decimal on the warehouse calendar (NaN where
        a tenor is missing, so a change across a gap is never taken).
    data_through: last date in the warehouse when the data were read.
    """

    returns: Mapping[str, pd.Series]
    panel: pd.DataFrame
    erc_weights: pd.DataFrame
    yields: pd.DataFrame
    data_through: str


def scoring_mask(label: str, dates: pd.DatetimeIndex) -> npt.NDArray[np.bool_]:
    """True where a target day may be backtested: not inside the constructed 30-year window
    for the 30Y index and the two books that hold it."""
    keep = np.ones(len(dates), dtype=bool)
    if label in HOLDS_30Y:
        lo, hi = CONSTRUCTED_30Y
        keep &= ~np.asarray((dates >= lo) & (dates <= hi))
    return keep


def common_panel(returns: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Log returns of every series between consecutive dates on which all of them trade."""
    if not returns:
        raise EmptySeriesError("no series")
    level = {k: r.cumsum() for k, r in returns.items()}
    common = pd.DatetimeIndex(sorted(set.intersection(*(set(s.index) for s in level.values()))))
    if len(common) < ERC_WINDOW + 2:
        raise EmptySeriesError(f"only {len(common)} common dates")
    wide = pd.DataFrame({k: s.reindex(common) for k, s in level.items()})
    return wide.diff().iloc[1:]


def erc_book(panel: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Book log returns and the weights at each monthly refit (see the module docstring)."""
    dates = pd.DatetimeIndex(panel.index)
    month = dates.to_period("M")
    starts = np.flatnonzero(np.r_[True, month[1:] != month[:-1]])
    starts = starts[starts >= ERC_WINDOW]
    if starts.size == 0:
        raise EmptySeriesError("no month start with three years of common returns")
    x = panel.to_numpy(dtype=float)
    weights = np.empty((starts.size, x.shape[1]))
    for k, i in enumerate(starts):
        cov = np.cov(x[i - ERC_WINDOW : i], rowvar=False)
        weights[k] = equal_risk_weights(cov)
    daily = np.repeat(weights, np.diff(np.r_[starts, x.shape[0]]), axis=0)
    book = book_returns(x[starts[0] :], daily)
    w = pd.DataFrame(weights, index=dates[starts], columns=panel.columns)
    return pd.Series(book, index=dates[starts[0] :], name=ERC), w


def check_before_holdout(decisions: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> None:
    """Refuse any trend-book input that reaches Pillar 7's sealed forward holdout."""
    if len(decisions) and decisions.max() > LAST_DECISION:
        raise ConfigError(f"a decision after {LAST_DECISION:%Y-%m-%d}: Pillar 7's holdout")
    if len(dates) and dates.max() > HISTORY_END:
        raise ConfigError(f"a date after {HISTORY_END:%Y-%m-%d}: Pillar 7's holdout is sealed")


def excess_log_returns(nav: pd.Series, cash_growth: pd.Series, after: pd.Timestamp) -> pd.Series:
    """Daily excess log return over USD cash, ln(NAV_t / NAV_t-1) - ln(cash growth_t), for
    days strictly after ``after`` (the fill of the first decision with positions)."""
    if not nav.index.equals(cash_growth.index):
        raise MisalignedDataError("nav and cash growth must share dates")
    if (nav <= 0).any() or (cash_growth <= 0).any():
        raise MisalignedDataError("nav and cash growth must be positive")
    r = np.log(nav).diff() - np.log(cash_growth)
    out = r[r.index > after].dropna()
    if out.empty:
        raise EmptySeriesError("no trend-book returns after the first fill")
    return out.rename(TREND)


def trend_book(settings: Settings) -> pd.Series:
    """Pillar 7 H4b, unchanged: daily net excess returns over cash, ending before the holdout."""
    market = fx_market(settings, bonds=tuple(INDICES))
    strategy = TrendPortfolio(decisions_for(market))
    check_before_holdout(strategy.decisions, market.dates)
    result = weights_engine.run(strategy, market, load_config(settings))
    cash, _ = market.accrual_factors()
    held = strategy.decision_weights(market).abs().sum(axis=1) > 0
    fills = fill_dates(strategy.decisions, market.dates)
    first = fills[held.reindex(fills.index).fillna(False).astype(bool)].iloc[0]
    out = excess_log_returns(result.nav, pd.Series(cash, index=market.dates), first)
    check_before_holdout(pd.DatetimeIndex([]), pd.DatetimeIndex(out.index))
    return out


def yields(settings: Settings) -> pd.DataFrame:
    """The seven constant-maturity yields in decimal (NaN where a tenor is missing). The
    30-year yield is set to NaN inside the constructed window (2002-02-19 to 2006-02-08), so
    an extrapolated value never enters the curve PCA."""
    y = access.series(settings, [YIELD_ID[m] for m in MATURITIES]) / 100.0
    y.columns = [f"{m}Y" for m in MATURITIES]
    y.index = pd.DatetimeIndex(y.index)
    lo, hi = CONSTRUCTED_30Y
    y.loc[(y.index >= lo) & (y.index <= hi), "30Y"] = np.nan
    return y.dropna(how="all")


def load_real(settings: Settings) -> RiskData:
    """Read every input from the warehouse (read-only)."""
    single = {label: d11.forecast_returns(settings, label) for label in SERIES}
    panel = common_panel(single)
    erc, weights = erc_book(panel)
    returns = {**single, ERC: erc, TREND: trend_book(settings)}
    return RiskData(returns, panel, weights, yields(settings), data_through(settings))


# ------------------------------------------------------------------ simulated stand-in


def _garch_path(n: int, rng: np.random.Generator, vol: float) -> npt.NDArray[np.float64]:
    from quant_research.vol.simulate import GarchSpec, simulate_garch

    v2 = vol**2
    spec = GarchSpec(kind="garch", omega=v2 * 0.02, alpha=0.06, beta=0.92, nu=6.0)
    r, _ = simulate_garch(spec, n, rng)
    return np.asarray(r)


def simulated_data(seed: int = 0, first_year: int = 1973) -> RiskData:
    """A stand-in with the real data's shape: the registered start dates (moved to
    ``first_year`` at the earliest), FX and Treasury calendars that differ on about 2% of
    days, a trend book and a seven-tenor curve. Used to run the whole study end to end
    before the real run; its numbers mean nothing."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(f"{first_year}-01-01", "2026-12-15")
    single: dict[str, pd.Series] = {}
    open_days = {"fx": rng.random(len(days)) > 0.02, "ust": rng.random(len(days)) > 0.02}
    for label in SERIES:
        start = max(pd.Timestamp(d11.FX_START.get(label, "1962-01-02")), days[0])
        own = days[(days >= start) & open_days["fx" if label in d11.FX_START else "ust"]]
        vol = 0.006 if label in d11.FX_START else 0.004
        single[label] = pd.Series(_garch_path(len(own), rng, vol), index=own, name=label)
    panel = common_panel(single)
    erc, weights = erc_book(panel)
    trend = pd.Series(_garch_path(len(days), rng, 0.007), index=days, name=TREND)
    level = 0.04 + np.cumsum(rng.standard_normal(len(days)) * 6e-4)
    slope = np.linspace(-0.5, 0.5, len(MATURITIES))
    curve = (
        level[:, None]
        + 0.01 * slope[None, :]
        + 1e-4 * rng.standard_normal((len(days), len(MATURITIES))).cumsum(axis=0)
    )
    y = pd.DataFrame(np.abs(curve) + 0.005, index=days, columns=[f"{m}Y" for m in MATURITIES])
    returns = {**single, ERC: erc, TREND: trend}
    return RiskData(returns, panel, weights, y, f"{days[-1]:%Y-%m-%d}")
