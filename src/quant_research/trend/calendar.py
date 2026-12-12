"""Month-end decision dates, and holding each decision until the next one."""

from __future__ import annotations

import pandas as pd

from quant_research.errors import EmptySeriesError, MisalignedDataError


def month_ends(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last date of each calendar month in ``dates`` (the decision dates). A month that
    is still running at the end of ``dates`` counts too: its last available date decides."""
    if len(dates) == 0:
        raise EmptySeriesError("no dates")
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise MisalignedDataError("dates must be increasing and unique")
    months = dates.to_period("M")
    last = pd.Series(dates, index=dates).groupby(months).max()
    return pd.DatetimeIndex(last.to_numpy())


def hold(decisions: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily targets from decisions: each row of ``decisions`` (indexed by decision dates,
    which must be in ``dates``) applies from its date until the next decision. Dates before
    the first decision are flat (zero)."""
    missing = decisions.index.difference(dates)
    if len(missing):
        raise MisalignedDataError(f"decision dates not in the calendar: {list(missing[:3])}")
    out = decisions.reindex(dates).ffill().fillna(0.0)
    return out
