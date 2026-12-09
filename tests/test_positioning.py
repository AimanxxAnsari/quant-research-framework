"""The pre-registered positioning tests on data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.futures.positioning import (
    align,
    deviation_from_norm,
    holm_adjust,
    lead_lag,
    net_positioning,
    seasonal_surprise,
)


def _weekly_stocks(years: int, shock: pd.Series | None = None) -> pd.Series:
    """Friday stocks with an exact seasonal pattern (the same change in each ISO week)."""
    idx = pd.date_range("2010-01-01", periods=52 * years, freq="W-FRI")
    week = np.minimum(np.asarray(idx.isocalendar().week, dtype=int), 52)
    change = 5.0 * np.sin(2 * np.pi * week / 52)
    s = pd.Series(1000 + np.cumsum(change), index=idx)
    return s if shock is None else s + shock.reindex(idx).fillna(0).cumsum()


def test_net_positioning_in_points_of_open_interest() -> None:
    idx = pd.DatetimeIndex(["2024-01-02"])
    net = net_positioning(
        pd.Series([300.0], idx), pd.Series([100.0], idx), pd.Series([1000.0], idx)
    )
    assert net.iloc[0] == pytest.approx(20.0)
    with pytest.raises(InvalidParameterError):
        net_positioning(pd.Series([1.0], idx), pd.Series([1.0], idx), pd.Series([0.0], idx))


def test_a_purely_seasonal_series_has_no_surprise() -> None:
    s = seasonal_surprise(_weekly_stocks(9))
    assert s.iloc[: 52 * 5].isna().all()  # five prior years are needed
    assert np.nanmax(np.abs(s)) < 1e-9


def test_a_planted_build_shows_up_as_a_surprise() -> None:
    base = _weekly_stocks(9)
    d = base.index[52 * 7 + 10]
    s = seasonal_surprise(_weekly_stocks(9, pd.Series({d: 30.0})))
    assert s.loc[d] == pytest.approx(30.0)
    assert deviation_from_norm(base).dropna().abs().max() < 1.0  # level follows its norm closely


def test_alignment_uses_the_report_for_the_previous_friday() -> None:
    tue = pd.DatetimeIndex(["2024-01-09", "2024-01-16"])
    surprise = pd.Series([7.0, 9.0], index=pd.DatetimeIndex(["2024-01-05", "2024-01-12"]))
    df = align(pd.Series([10.0, 12.0], index=tue), surprise)
    assert df["surprise"].tolist() == [7.0, 9.0] and df["dnet"].iloc[1] == pytest.approx(2.0)
    with pytest.raises(MisalignedDataError):
        align(
            pd.Series([10.0], index=tue[:1]),
            pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-04"])),
        )


def test_lead_lag_finds_a_planted_one_week_effect_and_nothing_else() -> None:
    rng = np.random.default_rng(3)
    n = 600
    idx = pd.date_range("2012-01-03", periods=n, freq="W-TUE")
    s = rng.normal(0, 4, n)
    dnet = rng.normal(0, 1, n)
    dnet[1:] += -0.5 * s[:-1] / 4  # a one-sd surprise moves next week's net by -0.5 points
    df = pd.DataFrame({"net": np.cumsum(dnet), "dnet": dnet, "surprise": s}, index=idx)
    res = {r.horizon: r for r in lead_lag(df)}
    assert res[1].b * res[1].sd_surprise == pytest.approx(-0.5, abs=0.1)
    assert res[1].p < 1e-6
    assert all(res[h].p > 0.01 for h in (2, 3, 4))
    adj = holm_adjust([r.p for r in res.values()])
    assert adj[0] < 0.05 and all(
        a >= p for a, p in zip(adj, [r.p for r in res.values()], strict=True)
    )
    with pytest.raises(InvalidParameterError):
        lead_lag(df, horizons=(0,))


def test_weeks_use_the_iso_year_at_year_boundaries() -> None:
    from quant_research.futures.positioning import iso_year_week

    year, week = iso_year_week(pd.DatetimeIndex(["2016-01-01", "2016-12-30", "2021-01-01"]))
    # 1 Jan 2016 and 1 Jan 2021 are in ISO week 53 of the previous year (folded into 52)
    assert list(zip(year, week, strict=True)) == [(2015, 52), (2016, 52), (2020, 52)]


def test_a_new_year_step_does_not_leak_into_the_norm() -> None:
    # each ISO year has its own constant level, so the five-year norm of any date is exactly its
    # ISO year minus 3; pooling a January date into the wrong year shifts it (the bug)
    from quant_research.futures.positioning import _prior_norm

    idx = pd.date_range("2008-01-04", "2024-12-27", freq="W-FRI")
    iso_year = np.asarray(idx.isocalendar().year, dtype=float)
    norm = _prior_norm(pd.Series(iso_year, index=idx), years=5).dropna()
    expected = np.asarray(norm.index.isocalendar().year, dtype=float) - 3
    assert np.max(np.abs(norm.to_numpy() - expected)) < 1e-9
