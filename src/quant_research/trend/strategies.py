"""Pillar 7 portfolios as backtest strategies (``backtest.strategy.Strategy``).

The decision dates come from the market's full trading calendar and are given to the strategy
up front. A trading calendar is known in advance, and fixing it keeps a truncated market
(the look-ahead check) from treating its last date as a month end.

Signals are rebuilt from the market itself, never from data held outside it, so the engine's
look-ahead check covers the rates too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from quant_research.backtest.market import Market
from quant_research.errors import ConfigError, MisalignedDataError
from quant_research.trend.bonds import carry_rolldown, par_duration
from quant_research.trend.calendar import hold
from quant_research.trend.carry import differentials, known_rate
from quant_research.trend.momentum import VOL_TARGET, ewma_vol, trailing_returns, tsmom_weights
from quant_research.trend.portfolios import equal_weights, rank_weights, top_bottom_weights

Weighting = Literal["top_bottom", "rank", "dollar"]
RATE_FILL_DAYS = 7  # carry a business-day rate over weekends to calendar month ends
MIN_CURRENCIES = 6  # pre-registration H1: a portfolio needs at least six currencies
LEG = 3  # pre-registration H1: three currencies long, three short


def _calendar_rate(market: Market, asset: str) -> pd.Series:
    """The asset's short rate on every calendar day, only where it has a price."""
    listed = market.asset_rate[asset].where(market.close[asset].notna())
    days = pd.date_range(market.dates[0], market.dates[-1], freq="D")
    return listed.reindex(days).ffill(limit=RATE_FILL_DAYS)


def known_differentials(market: Market, monthly: Mapping[str, pd.Series],
                        decisions: pd.DatetimeIndex) -> pd.DataFrame:  # fmt: skip
    """Foreign minus USD short rate as known at each decision, percent per annum. NaN where
    a currency has no price or no known rate yet. ``monthly`` holds, per currency, calendar-day
    flags that are True where its rate comes from a monthly average."""
    missing = sorted(set(market.assets) - set(monthly))
    if missing:
        raise ConfigError(f"no monthly-source flags for {missing}")
    known: dict[str, pd.Series] = {}
    for c in market.assets:
        rate = _calendar_rate(market, c)
        flags = monthly[c].reindex(rate.index)
        k = known_rate(rate, flags, decisions, strict=False)
        known[c] = k.where(market.close[c].reindex(decisions).notna())
    usd = market.cash_rate.reindex(decisions)  # fed funds is daily: known the same day
    if usd.isna().any():
        raise MisalignedDataError("decisions must be market dates")
    return differentials(known, usd)


@dataclass(frozen=True)
class CarryPortfolio:
    """Currencies ranked on their known interest differential at each month end.

    ``top_bottom`` is the headline HML_FX (pre-registration H1), ``rank`` the robustness
    weights, ``dollar`` the dollar factor (long every eligible currency). Every version holds
    cash on decisions with fewer than ``MIN_CURRENCIES`` eligible currencies.
    """

    decisions: pd.DatetimeIndex
    monthly: Mapping[str, pd.Series] = field(repr=False)
    weighting: Weighting = "top_bottom"

    @property
    def name(self) -> str:
        return f"FX carry ({self.weighting})"

    def decision_weights(self, market: Market) -> pd.DataFrame:
        """Weights at each decision inside the market's dates."""
        inside = self.decisions[
            (self.decisions >= market.dates[0]) & (self.decisions <= market.dates[-1])
        ]
        signal = known_differentials(market, self.monthly, pd.DatetimeIndex(inside))
        enough = signal.notna().sum(axis=1) >= MIN_CURRENCIES
        signal = signal.where(enough, axis=0)
        if self.weighting == "top_bottom":
            return top_bottom_weights(signal, LEG, MIN_CURRENCIES)
        if self.weighting == "rank":
            return rank_weights(signal)
        return equal_weights(signal)

    def target_weights(self, market: Market) -> pd.DataFrame:
        return hold(self.decision_weights(market), market.dates)


BondWeighting = Literal["top_bottom", "rank"]
HORIZON = 1.0 / 12.0  # pre-registration H3: carry and roll-down over one month
MIN_MATURITIES = 3  # k = (n - 1) // 2 needs n >= 3 for one bond a side


def duration_neutral_weights(signal: pd.DataFrame, duration: pd.DataFrame,
                             weighting: BondWeighting) -> pd.DataFrame:  # fmt: skip
    """Long the highest signals and short the lowest, each position divided by its duration
    so each leg has a duration of 1 year and the portfolio's is zero.

    ``top_bottom``: with n eligible, k = (n - 1) // 2 a side at +-1/(k D). ``rank``: rank
    weights (longs sum to 1, shorts to -1) divided by D. Dates with fewer than
    ``MIN_MATURITIES`` signals are flat."""
    if not signal.index.equals(duration.index) or list(signal.columns) != list(duration.columns):
        raise MisalignedDataError("signal and duration must be aligned")
    live = signal.notna() & duration.notna()
    enough = live.sum(axis=1) >= MIN_MATURITIES
    sig = signal.where(live).where(enough, axis=0)
    if weighting == "rank":
        base = rank_weights(sig)
    else:
        base = pd.DataFrame(0.0, index=sig.index, columns=sig.columns)
        for date, row in sig.iterrows():
            ranked = row.dropna().sort_values(kind="stable")
            k = (len(ranked) - 1) // 2
            if k < 1:
                continue
            base.loc[date, ranked.index[-k:]] = 1.0 / k
            base.loc[date, ranked.index[:k]] = -1.0 / k
    return (base / duration.where(live)).fillna(0.0)


@dataclass(frozen=True)
class BondCarryPortfolio:
    """Treasury maturities ranked on carry and roll-down per unit of duration at each month
    end, duration-neutral (pre-registration H3).

    ``curve`` holds daily constant-maturity yields in percent, one column per maturity in
    years. It is cut at the market's last date, so the engine's look-ahead check covers it.
    ``maturities`` maps each asset (a par-bond index) to its maturity, which must be a curve
    column: a maturity is eligible only where its own yield exists.
    """

    decisions: pd.DatetimeIndex
    curve: pd.DataFrame = field(repr=False)
    maturities: Mapping[str, float] = field(default_factory=dict)
    weighting: BondWeighting = "top_bottom"

    @property
    def name(self) -> str:
        return f"Bond carry ({self.weighting})"

    def signals(self, market: Market) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Carry and roll-down per unit of duration, and the duration, at each decision."""
        missing = sorted(set(self.maturities) - set(market.assets))
        if missing:
            raise ConfigError(f"assets not in the market: {missing}")
        inside = pd.DatetimeIndex(
            self.decisions[
                (self.decisions >= market.dates[0]) & (self.decisions <= market.dates[-1])
            ]
        )
        curve = self.curve.loc[: market.dates[-1]].reindex(inside) / 100.0
        rf = market.cash_rate.reindex(inside) / 100.0
        sig, dur = {}, {}
        for asset, n in self.maturities.items():
            if n not in curve.columns:
                raise ConfigError(f"maturity {n} of {asset} is not a curve column")
            y_n = curve[n]
            d_n = pd.Series(par_duration(y_n.to_numpy(), n), index=inside)
            c = carry_rolldown(curve, n, rf, HORIZON)
            ok = y_n.notna() & c.notna() & market.close[asset].reindex(inside).notna()
            sig[asset], dur[asset] = (c / d_n).where(ok), d_n.where(ok)
        return pd.DataFrame(sig), pd.DataFrame(dur)

    def decision_weights(self, market: Market) -> pd.DataFrame:
        signal, duration = self.signals(market)
        w = duration_neutral_weights(signal, duration, self.weighting)
        return w.reindex(columns=market.assets, fill_value=0.0)

    def target_weights(self, market: Market) -> pd.DataFrame:
        return hold(self.decision_weights(market), market.dates)


def excess_log_index(market: Market) -> pd.DataFrame:
    """Cumulative log excess return of one unit of each asset over USD cash, accrued as the
    engine accrues it (price change times the asset's own interest, over cash growth). NaN
    before an asset's first price; days carried forward add no price change."""
    cash, assets = market.accrual_factors()
    close = market.close
    px = close.to_numpy(dtype=float)
    ratio = np.full_like(px, np.nan)
    ratio[1:] = px[1:] / px[:-1]
    daily = pd.DataFrame(np.log(ratio * assets / cash[:, None]), index=close.index,
                         columns=close.columns)  # fmt: skip
    return daily.fillna(0.0).cumsum().where(close.notna())


def _inside(decisions: pd.DatetimeIndex, market: Market) -> pd.DatetimeIndex:
    keep = (decisions >= market.dates[0]) & (decisions <= market.dates[-1])
    return pd.DatetimeIndex(decisions[keep])


@dataclass(frozen=True)
class MomentumPortfolio:
    """Currencies ranked on their trailing excess return (pre-registration H4a): the index at
    decision t - ``skip`` minus its value at t - ``skip`` - ``months``. The headline is
    months=11, skip=1 (decision t-12 to t-1); the no-skip version is months=12, skip=0."""

    decisions: pd.DatetimeIndex
    weighting: Literal["top_bottom", "rank"] = "top_bottom"
    months: int = 11
    skip: int = 1

    @property
    def name(self) -> str:
        return f"FX momentum ({self.weighting}, {self.months}+{self.skip})"

    def signals(self, market: Market) -> pd.DataFrame:
        inside = _inside(self.decisions, market)
        trailing = trailing_returns(excess_log_index(market), inside, self.months, self.skip)
        return trailing.where(market.close.reindex(inside).notna())

    def decision_weights(self, market: Market) -> pd.DataFrame:
        signal = self.signals(market)
        enough = signal.notna().sum(axis=1) >= MIN_CURRENCIES
        signal = signal.where(enough, axis=0)
        if self.weighting == "rank":
            return rank_weights(signal)
        return top_bottom_weights(signal, LEG, MIN_CURRENCIES)

    def target_weights(self, market: Market) -> pd.DataFrame:
        return hold(self.decision_weights(market), market.dates)


@dataclass(frozen=True)
class TrendPortfolio:
    """Volatility-scaled time-series momentum (Moskowitz, Ooi and Pedersen 2012; H4b): weight
    sign(12-month excess return) x target / (N x EWMA volatility), scaled down as a whole
    when the gross weight would exceed ``max_gross``."""

    decisions: pd.DatetimeIndex
    target: float = VOL_TARGET
    max_gross: float = 4.0
    assets: tuple[str, ...] = ()  # a subset to trade (reported alongside); empty means all
    always_long: bool = False  # exploratory benchmark: same sizes, sign always +1

    @property
    def name(self) -> str:
        side = ", always long" if self.always_long else ""
        return f"Trend ({self.target:.0%} per asset{side})"

    def uncapped(self, market: Market) -> pd.DataFrame:
        cols = list(self.assets) or market.assets
        missing = sorted(set(cols) - set(market.assets))
        if missing:
            raise ConfigError(f"assets not in the market: {missing}")
        inside = _inside(self.decisions, market)
        index = excess_log_index(market)[cols]
        trailing = trailing_returns(index, inside, 12, 0)
        trailing = trailing.where(market.close[cols].reindex(inside).notna())
        if self.always_long:
            trailing = trailing.where(trailing.isna(), 1.0)
        daily = pd.DataFrame(np.expm1(index.diff().to_numpy(dtype=float)), index=index.index,
                             columns=index.columns)  # fmt: skip
        vol = ewma_vol(daily).reindex(inside)
        w = tsmom_weights(trailing, vol, self.target)
        return w.reindex(columns=market.assets, fill_value=0.0)

    def decision_weights(self, market: Market) -> pd.DataFrame:
        w = self.uncapped(market)
        gross = w.abs().sum(axis=1)
        scale = (self.max_gross / gross).clip(upper=1.0).fillna(1.0)
        return w.mul(scale, axis=0)

    def capped_decisions(self, market: Market) -> int:
        """How many decisions the leverage cap scaled down."""
        return int((self.uncapped(market).abs().sum(axis=1) > self.max_gross).sum())

    def target_weights(self, market: Market) -> pd.DataFrame:
        return hold(self.decision_weights(market), market.dates)
