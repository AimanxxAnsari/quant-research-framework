"""Exchange business days and last trading days for NYMEX crude oil (CL) and natural gas (NG).

The rules are the published contract specifications, encoded as code (no exchange data is used):

* **CL (WTI crude oil):** trading terminates 3 business days before the 25th calendar day of the
  month before the contract month; if the 25th is not a business day, 4 business days before it.
* **NG (Henry Hub natural gas):** trading terminates on the 3rd last business day of the month
  before the contract month.

Business days follow the NYSE-style holiday set CME energy uses for settlement: New Year's Day,
Martin Luther King Jr. Day (from 1998), Presidents' Day, Good Friday, Memorial Day, Juneteenth
(from 2022), Independence Day, Labor Day, Thanksgiving and Christmas, with weekend holidays
observed on the nearest weekday (a Saturday New Year's Day is not moved back into December),
plus the one-off market closures listed in ``SPECIAL_CLOSURES``. Older or unusual exchange
schedules can differ; the tests pin the rules to known expiry dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import pandas as pd
from dateutil.relativedelta import MO
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

from quant_research.errors import InvalidParameterError

MONTH_CODES = "FGHJKMNQUVXZ"  # January to December

SPECIAL_CLOSURES = (
    "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14",  # September 11
    "2004-06-11",  # President Reagan's funeral
    "2007-01-02",  # President Ford's funeral
    "2012-10-29", "2012-10-30",  # Hurricane Sandy
    "2018-12-05",  # President G. H. W. Bush's funeral
    "2025-01-09",  # President Carter's funeral
)  # fmt: skip


class ExchangeHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        Holiday(
            "MLK Day",
            month=1,
            day=1,
            offset=pd.DateOffset(weekday=MO(3)),
            start_date=pd.Timestamp("1998-01-01"),
        ),  # fmt: skip
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday(
            "Juneteenth",
            month=6,
            day=19,
            start_date=pd.Timestamp("2022-01-01"),
            observance=nearest_workday,
        ),  # fmt: skip
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache(maxsize=1)
def _holidays() -> frozenset[date]:
    days = ExchangeHolidays().holidays(start="1980-01-01", end="2060-12-31")
    return frozenset(
        [*(d.date() for d in days), *(date.fromisoformat(s) for s in SPECIAL_CLOSURES)]
    )


def is_business_day(d: date) -> bool:
    """True on a weekday that is not an exchange holiday."""
    return d.weekday() < 5 and d not in _holidays()


def business_days(start: date, end: date) -> pd.DatetimeIndex:
    """Exchange business days from ``start`` to ``end``, both included."""
    if end < start:
        raise InvalidParameterError("end must not be before start")
    days = pd.bdate_range(start, end)
    return days[[d.date() not in _holidays() for d in days]]


def _shift(d: date, n: int) -> date:
    """The n-th business day strictly before ``d`` (n >= 1)."""
    out, seen = pd.Timestamp(d), 0
    while seen < n:
        out -= pd.Timedelta(days=1)
        seen += is_business_day(out.date())
    return out.date()


def business_day_before(d: date, n: int) -> date:
    """The n-th exchange business day strictly before ``d``; n = 0 returns ``d`` itself."""
    if n < 0:
        raise InvalidParameterError("n must not be negative")
    return d if n == 0 else _shift(d, n)


def _prior_month(year: int, month: int) -> tuple[int, int]:
    if not (1 <= month <= 12):
        raise InvalidParameterError(f"month must be 1 to 12, got {month}")
    return (year - 1, 12) if month == 1 else (year, month - 1)


def cl_last_trade(year: int, month: int) -> date:
    """Last trading day of the CL contract for delivery in ``year``-``month``."""
    y, m = _prior_month(year, month)
    the_25th = date(y, m, 25)
    return _shift(the_25th, 3 if is_business_day(the_25th) else 4)


def ng_last_trade(year: int, month: int) -> date:
    """Last trading day of the NG contract for delivery in ``year``-``month``."""
    _prior_month(year, month)  # validates the month
    return _shift(date(year, month, 1), 3)  # 3rd business day before the 1st = 3rd last of prior


@dataclass(frozen=True)
class Contract:
    """One futures contract: its root, delivery month and last trading day."""

    root: str
    year: int
    month: int
    last_trade: date

    @property
    def code(self) -> str:
        """Exchange-style code, e.g. 'CLK2020' for May 2020 crude."""
        return f"{self.root}{MONTH_CODES[self.month - 1]}{self.year}"

    @property
    def delivery(self) -> date:
        return date(self.year, self.month, 1)


LAST_TRADE = {"CL": cl_last_trade, "NG": ng_last_trade}


def contract(root: str, year: int, month: int) -> Contract:
    if root not in LAST_TRADE:
        raise InvalidParameterError(f"unknown root {root!r}; known: {sorted(LAST_TRADE)}")
    return Contract(root, year, month, LAST_TRADE[root](year, month))


def listed(root: str, on: date, n: int) -> list[Contract]:
    """The ``n`` nearest contracts still trading on ``on`` (front month first): position k on
    the curve is element k - 1. A contract trades up to and including its last trading day."""
    if n < 1:
        raise InvalidParameterError("n must be at least 1")
    out: list[Contract] = []
    y, m = on.year, on.month
    while len(out) < n:
        c = contract(root, y, m)
        if c.last_trade >= on:
            out.append(c)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def years_to_expiry(on: date, c: Contract) -> float:
    """Time from ``on`` to the contract's last trading day in years (calendar days / 365)."""
    return (c.last_trade - on).days / 365.0
