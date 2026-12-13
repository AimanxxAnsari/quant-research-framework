"""Pillar 6 real-data study: registered constants, the half-year calendar and market loading.

Everything here is fixed by docs/projects/pillar-6/PREREGISTRATION.md (sections 2 and 3).
Loading a market computes no statistic; the study driver refuses to run before the
pre-registration tag exists.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd

from quant_research.backtest.data import load_market
from quant_research.backtest.market import Market
from quant_research.data import access, rates
from quant_research.data.settings import Settings
from quant_research.errors import EmptySeriesError, InvalidParameterError

DEV_END = "2019-12-31"
HOLDOUT_START = "2020-01-01"
FORWARD_NOT_BEFORE = "2027-12-01"
N_FORM = 756
SEED = 2026
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 3.0)

YIELD_ID = {2: "DGS2", 3: "DGS3", 5: "DGS5", 7: "DGS7", 10: "DGS10", 20: "DGS20", 30: "DGS30"}
INDEX_ID = {m: f"UST{m}Y_TR" for m in YIELD_ID}
BUTTERFLIES: tuple[tuple[int, int, int], ...] = (
    (2, 3, 5), (3, 5, 7), (5, 7, 10), (7, 10, 20), (10, 20, 30),
    (2, 5, 10), (5, 10, 30), (2, 10, 30),
)  # fmt: skip
THIRTY_FROM = pd.Timestamp("2006-02-09")  # DGS30 is not a market yield before this

ORDER = ("EUR", "GBP", "AUD", "NZD", "JPY", "CHF", "CAD", "NOK", "SEK")
SHORT_LIST: tuple[tuple[str, str], ...] = (
    ("AUD", "NZD"), ("AUD", "CAD"), ("NZD", "CAD"), ("NOK", "SEK"), ("EUR", "GBP"), ("EUR", "CHF"),
)  # fmt: skip
SCREEN: tuple[tuple[str, str], ...] = tuple(combinations(ORDER, 2))  # y comes first in ORDER
CHF_FLOOR = (pd.Timestamp("2011-09-06"), pd.Timestamp("2015-01-15"))


@dataclass(frozen=True)
class Window:
    """One trading half-year of one asset: row positions in that asset's market."""

    label: str  # e.g. "2003H2"
    first: int  # first trading row
    last: int  # last trading row (inclusive)

    @property
    def form_start(self) -> int:
        return self.first - N_FORM


def half_years(
    dates: pd.DatetimeIndex,
    valid: np.ndarray,
    start: str | None,
    end: str,
    blocked: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> list[Window]:
    """Trading half-years (1 Jan to 30 Jun, 1 Jul to 31 Dec) inside [start, end] that are
    preceded by N_FORM rows and have complete data from formation start to the last trading
    day. The last half-year is cut at the asset's last complete row (or at ``end``). A window
    whose formation or trading days touch ``blocked`` (EUR/CHF floor) is dropped."""
    ok = np.asarray(valid, dtype=bool)
    if len(ok) != len(dates):
        raise InvalidParameterError("valid must have one entry per date")
    if not ok.any():
        raise EmptySeriesError("no complete rows")
    last_ok = int(np.flatnonzero(ok)[-1])
    lo = pd.Timestamp(start) if start else dates[0]
    hi = pd.Timestamp(end)
    key = dates.year * 2 + (dates.month > 6)
    out = []
    for k in np.unique(key):
        rows = np.flatnonzero(key == k)
        rows = rows[(dates[rows] >= lo) & (dates[rows] <= hi) & (rows <= last_ok)]
        if len(rows) < 3 or rows[0] < N_FORM:
            continue
        a, b = int(rows[0]), int(rows[-1])
        if not ok[a - N_FORM : b + 1].all():
            continue
        if blocked and dates[a - N_FORM] <= blocked[1] and dates[b] >= blocked[0]:
            continue
        out.append(Window(f"{k // 2}H{k % 2 + 1}", a, b))
    return out


def segment(market: Market, w: Window) -> Market:
    """The market from the day before the half-year to its last day, so every trading day has
    a return. Starts flat, as every half-year does."""
    rows = slice(w.first - 1, w.last + 1)

    def cut(f: pd.DataFrame | None) -> pd.DataFrame | None:
        return None if f is None else f.iloc[rows]

    return replace(
        market,
        open=market.open.iloc[rows],
        close=market.close.iloc[rows],
        asset_rate=market.asset_rate.iloc[rows],
        cash_rate=market.cash_rate.iloc[rows],
        high_prices=cut(market.high_prices),
        low_prices=cut(market.low_prices),
    )


@dataclass(frozen=True)
class PairData:
    y: str
    x: str
    market: Market  # columns [y, x], FX fixings, short rates for carry and cash
    valid: np.ndarray  # both fixings present

    @property
    def name(self) -> str:
        return f"{self.y}/{self.x}"


def _rate_range(settings: Settings, ccys: list[str]) -> tuple[str, str]:
    first, last = [], []
    for c in ["USD", *ccys]:
        r = rates.short_rates(settings, [c]).iloc[:, 0].dropna()
        first.append(r.index[0])
        last.append(r.index[-1])
    return f"{max(first):%Y-%m-%d}", f"{min(last):%Y-%m-%d}"


def combine_pair(a: Market, b: Market) -> Market:
    """One market from two single-currency markets, on the days both have a fixing. The H.10
    release sometimes has one currency and not the other (a few days in the early 1970s); a
    pair cannot be traded on those days, and a union calendar would leave a gap mid-history."""
    idx = a.dates.intersection(b.dates)

    def both(f: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([f.reindex(idx), g.reindex(idx)], axis=1)

    return Market(
        open=both(a.open, b.open),
        close=both(a.close, b.close),
        asset_class={**a.asset_class, **b.asset_class},
        asset_rate=both(a.asset_rate, b.asset_rate),
        asset_day_count={**a.asset_day_count, **b.asset_day_count},
        cash_rate=a.cash_rate.reindex(idx),
        cash_day_count=a.cash_day_count,
        high_prices=both(a.high, b.high),
        low_prices=both(a.low, b.low),
    )


def load_pair(settings: Settings, y: str, x: str) -> PairData:
    start, end = _rate_range(settings, [y, x])
    m = combine_pair(load_market(settings, fx=[y], start=start, end=end),
                     load_market(settings, fx=[x], start=start, end=end))  # fmt: skip
    return PairData(y, x, m, m.close[[y, x]].notna().all(axis=1).to_numpy())


@dataclass(frozen=True)
class FlyData:
    legs: tuple[int, int, int]
    market: Market  # columns: the three par-bond indices (wing, belly, wing)
    yields: pd.DataFrame  # decimals, same dates and order
    valid: np.ndarray

    @property
    def name(self) -> str:
        return "-".join(str(m) for m in self.legs)


def load_fly(settings: Settings, legs: tuple[int, int, int]) -> FlyData:
    m = load_market(settings, etfs=[INDEX_ID[t] for t in legs])
    ylds = access.series(settings, [YIELD_ID[t] for t in legs]).reindex(m.dates) / 100.0
    ok = ylds.notna().all(axis=1).to_numpy() & m.close.notna().all(axis=1).to_numpy()
    if 30 in legs:
        ok &= np.asarray(m.dates >= THIRTY_FROM)
    return FlyData(legs, m, ylds, ok)
