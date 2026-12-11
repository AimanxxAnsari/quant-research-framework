"""Public price series: par-bond pricing and returns against known answers, gap handling, and
the price rows built from observations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant_research.data import public_prices as pp
from quant_research.errors import EmptySeriesError, InvalidParameterError


def test_par_bond_is_at_par_when_yield_equals_coupon() -> None:
    y = np.array([0.0, 0.01, 0.05, 0.12])
    for years in (0.3, 2.0, 9.997, 30.0):
        assert pp.par_price(y, y, np.full(4, years)) == pytest.approx(np.ones(4), abs=1e-12)


def test_textbook_price_ten_year_five_percent_at_six() -> None:
    # 20 coupons of 2.5 and 100 at the end, discounted at 3% a half-year: 92.5613
    p = pp.par_price(np.array([0.06]), np.array([0.05]), np.array([10.0]))[0]
    assert 100 * p == pytest.approx(92.5613, abs=1e-4)


def test_constant_yield_earns_only_the_carry() -> None:
    dates = pd.date_range("2024-01-01", periods=366, freq="D")
    r = pp.par_bond_returns(dates, np.full(366, 5.0), maturity=10)
    assert np.isnan(r[0]) and r[1:] == pytest.approx(np.full(365, 0.05 / 365), abs=1e-14)
    assert np.prod(1 + r[1:]) == pytest.approx((1 + 0.05 / 365) ** 365, rel=1e-12)


def test_small_yield_move_matches_modified_duration() -> None:
    # a 1 bp rise overnight on a 10-year par bond at 4%: return = carry - D * dy (+ tiny convexity)
    y, dy, dt = 0.04, 1e-4, 1 / 365
    n, f = 20, 2
    duration = (1 - (1 + y / f) ** -n) / y  # modified duration of a par bond, years
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    r = pp.par_bond_returns(dates, np.array([4.0, 4.01]), maturity=10)[1]
    assert r == pytest.approx(y * dt - duration * dy, abs=2e-6)  # within half a cent per 100


def test_inputs_are_checked() -> None:
    with pytest.raises(EmptySeriesError):
        pp.par_bond_returns(pd.DatetimeIndex(["2024-01-01"]), np.array([4.0]), 10)
    with pytest.raises(InvalidParameterError):
        pp.par_bond_returns(
            pd.DatetimeIndex(["2024-01-02", "2024-01-01"]), np.array([4.0, 4.0]), 10
        )
    with pytest.raises(InvalidParameterError):
        pp.par_price(np.array([0.05]), np.array([0.05]), np.array([0.0]))


def test_series_start_after_their_last_long_gap() -> None:
    d = pd.DatetimeIndex(["2002-02-15", "2002-02-18", "2006-02-09", "2006-02-10"])
    assert pp.start_after_gaps(d) == 2
    assert pp.start_after_gaps(d[2:]) == 0


def _obs(series: str, values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"series_id": series, "date": dates, "value": values,
                         "source_id": "fred", "retrieved_at": "t", "raw_sha256": "h"})  # fmt: skip


def test_price_rows_from_observations() -> None:
    obs = pd.concat([_obs("DGS10", [5.0, 5.0, 5.0]), _obs("SPOT", [80.0, 81.0, 79.5])])
    specs = {"BOND": {"series": "DGS10", "kind": "par_bond", "maturity": 10},
             "OIL": {"series": "SPOT", "kind": "spot"},
             "LATER": {"series": "NOT_COLLECTED", "kind": "spot"}}  # fmt: skip
    p = pp.build_public_prices(obs, specs)
    assert set(p["ticker"]) == {"BOND", "OIL"}  # the uncollected one is left to the checks
    bond = p[p["ticker"] == "BOND"]
    assert bond["close"].tolist() == pytest.approx([100.0, 100 * (1 + 0.05 / 365),
                                                     100 * (1 + 0.05 / 365) ** 2])  # fmt: skip
    oil = p[p["ticker"] == "OIL"]
    assert oil["open"].tolist() == oil["close"].tolist() == [80.0, 81.0, 79.5]
    assert p["high"].isna().all() and set(p["source_id"]) == {"public:fred"}
    with pytest.raises(InvalidParameterError):
        pp.build_public_prices(
            _obs("SPOT", [10.0, -37.6]), {"OIL": {"series": "SPOT", "kind": "spot"}}
        )
    assert math.isclose(pp.BASE, 100.0)


def test_maturity_sentence_is_computed_from_the_table() -> None:
    from quant_research.studies.public_prices import _ladder

    def tab(ret: list[float], vol: list[float]) -> pd.DataFrame:
        idx = ["UST2Y_TR", "UST5Y_TR", "UST10Y_TR", "OTHER"]
        return pd.DataFrame({"annual return": [*ret, 0.04], "annual volatility": [*vol, 0.4]},
                            index=idx)  # fmt: skip

    assert "both rise" in _ladder(tab([0.05, 0.055, 0.06], [0.02, 0.05, 0.07]), 1993)
    assert "volatility rises" in _ladder(tab([0.05, 0.045, 0.06], [0.02, 0.05, 0.07]), 1993)
    assert "do not line up" in _ladder(tab([0.05, 0.045, 0.06], [0.02, 0.01, 0.07]), 1993)
    assert _ladder(tab([0.05, 0.055, 0.06], [0.02, 0.05, 0.07]), 1993).startswith("Since 1993")


def test_common_start_is_the_latest_first_price() -> None:
    from quant_research.studies.public_prices import common_start

    d = pd.date_range("2020-01-01", periods=5)
    px = pd.DataFrame({"A": [1.0, 2, 3, 4, 5], "B": [np.nan, np.nan, 1, 2, 3]}, index=d)
    assert common_start(px) == d[2]
