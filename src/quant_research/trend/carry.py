"""Interest rates as known at a decision, interest differentials, and the forward premium.

Rates are percent per annum, simple, on a calendar-day index (``data.rates.short_rates``).
A monthly OECD average for month m is published weeks after month m ends (ADR-0008), so at a
decision in month m a signal may use only month m-1's average; a daily rate is known the same
day. Whether a currency's rate came from a monthly source can change over time (EUR switches
from the OECD monthly average to daily ESTR on 1 Oct 2019), so the rule is applied date by date.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from quant_research.errors import MisalignedDataError, MissingValuesError

DAYS_PER_YEAR = 365.0  # year fraction of a holding period, for differentials across currencies


def known_rate(rate: pd.Series, monthly: pd.Series, decisions: pd.DatetimeIndex,
               strict: bool = True) -> pd.Series:  # fmt: skip
    """The rate a signal may use at each decision date.

    ``rate`` and ``monthly`` share a calendar-day index; ``monthly`` is True on days whose
    value comes from a monthly average. On those days the previous month's value is used
    (its last calendar day), otherwise the same day's value. With ``strict=False`` a decision
    whose rate is not known yet (before a currency's history starts) gets NaN instead of an
    error, so a portfolio can leave that currency out.
    """
    if not rate.index.equals(monthly.index):
        raise MisalignedDataError("rate and monthly must share an index")
    same_day = rate.reindex(decisions)
    flags = monthly.reindex(decisions)
    if strict and (flags.isna().any() or same_day.isna().any()):
        raise MissingValuesError("decision dates outside the rate's range")
    prev_month_end = (decisions.to_period("M") - 1).to_timestamp(how="end").normalize()
    lagged = pd.Series(rate.reindex(prev_month_end).to_numpy(), index=decisions)
    out = same_day.where(~flags.fillna(False).astype(bool), lagged).where(flags.notna())
    if strict and out.isna().any():
        raise MissingValuesError("no rate for the month before some decisions")
    out.name = rate.name
    return out


def differentials(known: Mapping[str, pd.Series], base: pd.Series) -> pd.DataFrame:
    """Foreign rate minus the base (USD) rate at each decision, percent per annum."""
    frame = pd.DataFrame(dict(known))
    if not frame.index.equals(base.index):
        raise MisalignedDataError("foreign and base rates must share the decision dates")
    return frame.sub(base, axis=0)


def forward_premium(diff: pd.DataFrame, year_fraction: pd.Series) -> pd.DataFrame:
    """Forward premium per holding period under covered interest parity:
    ``(i_usd - i_foreign) x tau`` as a fraction, from differentials in percent per annum and
    each period's year fraction (index aligned with ``diff``)."""
    if not year_fraction.index.equals(diff.index):
        raise MisalignedDataError("year fractions must share the decision dates")
    return -diff.mul(year_fraction, axis=0) / 100.0


def year_fractions(decisions: pd.DatetimeIndex) -> pd.Series:
    """Calendar days from each decision to the next over 365 (the last decision gets NaN)."""
    days = pd.Series(decisions, index=decisions).diff().shift(-1).dt.days
    return pd.Series((days / DAYS_PER_YEAR).to_numpy(dtype=float), index=decisions)
