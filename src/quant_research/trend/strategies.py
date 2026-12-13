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

import pandas as pd

from quant_research.backtest.market import Market
from quant_research.errors import ConfigError, MisalignedDataError
from quant_research.trend.calendar import hold
from quant_research.trend.carry import differentials, known_rate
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
