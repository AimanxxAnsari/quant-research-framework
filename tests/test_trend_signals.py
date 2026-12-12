"""Pillar 7 signals and portfolios: month-end decisions, rates as known at a decision (monthly
averages lagged a month, daily rates same day, switching date by date), differentials and the
forward premium, tercile / rank / equal weights, and no look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.trend.calendar import hold, month_ends
from quant_research.trend.carry import (
    differentials,
    forward_premium,
    known_rate,
    year_fractions,
)
from quant_research.trend.portfolios import equal_weights, rank_weights, tercile_weights


def test_month_ends_and_hold() -> None:
    dates = pd.bdate_range("2020-01-27", "2020-03-04")
    ends = month_ends(dates)
    assert list(ends.strftime("%Y-%m-%d")) == ["2020-01-31", "2020-02-28", "2020-03-04"]
    dec = pd.DataFrame({"A": [1.0, -1.0]}, index=ends[:2])
    held = hold(dec, dates)
    assert held.loc["2020-01-30", "A"] == 0.0  # before the first decision: flat
    assert held.loc["2020-01-31", "A"] == 1.0 and held.loc["2020-02-27", "A"] == 1.0
    assert held.loc["2020-02-28", "A"] == -1.0 and held.loc["2020-03-04", "A"] == -1.0
    with pytest.raises(EmptySeriesError):
        month_ends(pd.DatetimeIndex([]))
    with pytest.raises(MisalignedDataError):
        hold(pd.DataFrame({"A": [1.0]}, index=[pd.Timestamp("2020-02-01")]), dates)


def _calendar_rate() -> tuple[pd.Series, pd.Series]:
    days = pd.date_range("2019-07-01", "2019-12-31", freq="D")
    # a monthly average of 1% in Jul, 2% in Aug, ... constant within each month until Sep;
    # from 1 Oct a daily series that rises by 0.01 every day
    monthly = days < pd.Timestamp("2019-10-01")
    level = np.where(monthly, days.month - 6.0, 10.0 + 0.01 * np.arange(len(days)))
    return pd.Series(level, index=days, name="EUR"), pd.Series(monthly, index=days)


def test_known_rate_lags_monthly_averages_and_switches_to_daily() -> None:
    rate, monthly = _calendar_rate()
    dec = pd.DatetimeIndex(["2019-08-30", "2019-09-30", "2019-10-31", "2019-11-29"])
    k = known_rate(rate, monthly, dec)
    assert k.name == "EUR"
    assert k.loc["2019-08-30"] == 1.0  # August's average is not out yet: July's
    assert k.loc["2019-09-30"] == 2.0  # August's
    assert k.loc["2019-10-31"] == rate.loc["2019-10-31"]  # daily: same day
    assert k.loc["2019-11-29"] == rate.loc["2019-11-29"]
    with pytest.raises(MissingValuesError):
        known_rate(rate, monthly, pd.DatetimeIndex(["2019-07-31"]))  # no June value


def test_known_rate_has_no_look_ahead() -> None:
    rate, monthly = _calendar_rate()
    dec = pd.DatetimeIndex(["2019-08-30", "2019-09-30", "2019-10-31", "2019-11-29"])
    full = known_rate(rate, monthly, dec)
    for d in dec:
        cut = rate.loc[:d], monthly.loc[:d]
        assert known_rate(*cut, pd.DatetimeIndex([d])).iloc[0] == full.loc[d]


def test_differentials_and_forward_premium() -> None:
    dec = pd.DatetimeIndex(["2020-01-31", "2020-02-29", "2020-03-31"])
    usd = pd.Series([1.0, 1.0, 1.0], index=dec)
    diff = differentials({"AUD": pd.Series([4.0, 3.0, 2.0], index=dec)}, usd)
    assert diff["AUD"].tolist() == [3.0, 2.0, 1.0]
    tau = year_fractions(dec)
    assert tau.iloc[0] == pytest.approx(29 / 365) and np.isnan(tau.iloc[-1])
    fp = forward_premium(diff, tau)
    # a currency paying 3% more than USD trades at a forward discount of 3% x 29/365
    assert fp["AUD"].iloc[0] == pytest.approx(-0.03 * 29 / 365)
    with pytest.raises(MisalignedDataError):
        differentials({"AUD": usd.iloc[:2]}, usd)


def test_terciles() -> None:
    sig = pd.DataFrame([[5.0, 1.0, 3.0, 9.0, 7.0, 2.0, 4.0, 8.0, 6.0]],
                       columns=list("ABCDEFGHI"))  # fmt: skip
    w = tercile_weights(sig).iloc[0]
    assert set(w[w > 0].index) == {"D", "H", "E"} and set(w[w < 0].index) == {"B", "F", "C"}
    assert w[w > 0].tolist() == [pytest.approx(1 / 3)] * 3
    assert w.sum() == pytest.approx(0.0) and w.abs().sum() == pytest.approx(2.0)
    # one currency missing (EUR before 1999): eight left, k = 2 each side
    sig.loc[0, "A"] = np.nan
    w = tercile_weights(sig).iloc[0]
    assert (w > 0).sum() == 2 and (w < 0).sum() == 2 and w["A"] == 0.0
    # fewer than three priced: flat
    few = pd.DataFrame([[1.0, 2.0, np.nan]], columns=list("ABC"))
    assert tercile_weights(few).iloc[0].abs().sum() == 0.0
    with pytest.raises(InvalidParameterError):
        tercile_weights(pd.DataFrame([[1.0, 2.0]], columns=list("AB")))


def test_rank_and_equal_weights() -> None:
    sig = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, np.nan]], columns=list("ABCDE"))
    w = rank_weights(sig).iloc[0]
    # ranks 1..4 centred: -1.5, -0.5, 0.5, 1.5; longs scaled to sum 1
    assert w.tolist() == pytest.approx([-0.75, -0.25, 0.25, 0.75, 0.0])
    e = equal_weights(sig).iloc[0]
    assert e.tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25, 0.0])
