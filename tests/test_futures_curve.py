"""Curve analytics: hand-worked carry numbers, the exact factor inversion and the storage link."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.futures.curve import (
    convenience_yield,
    roll_yield,
    short_factor,
    spread,
    storage_regression,
)
from quant_research.futures.simulate import CRUDE, GAS, MarketSpec, simulate_market


def _two(f1: float, f2: float, t1: float = 0.1, t2: float = 0.2) -> pd.DataFrame:
    d = pd.Timestamp("2024-01-02")
    return pd.DataFrame({"date": [d, d], "position": [1, 2], "tau": [t1, t2], "price": [f1, f2]})


def test_hand_worked_carry() -> None:
    f = _two(100.0, 101.0)
    assert roll_yield(f).iloc[0] == pytest.approx(-np.log(1.01) / 0.1)  # contango: negative
    assert convenience_yield(f, rate=0.05).iloc[0] == pytest.approx(0.05 - np.log(1.01) / 0.1)
    assert roll_yield(_two(101.0, 100.0)).iloc[0] > 0  # backwardation: positive


@pytest.mark.parametrize("spec", [CRUDE, GAS])
def test_short_factor_is_recovered_exactly(spec: MarketSpec) -> None:
    m = simulate_market(MarketSpec(spec.root, spec.params, spec.season, start=date(2019, 1, 2),
                                   end=date(2020, 12, 31), spot0=spec.spot0))  # fmt: skip
    chi = short_factor(m.futures, spec.params, spec.season, near=2, far=3)
    assert np.max(np.abs(chi - m.states.loc[chi.index, "chi"])) < 1e-9


def test_storage_link_is_recovered_within_standard_errors() -> None:
    m = simulate_market(
        MarketSpec("CL", CRUDE.params, start=date(2010, 1, 4), end=date(2024, 12, 31))
    )
    chi = short_factor(m.futures, CRUDE.params, near=2, far=3)
    fit = storage_regression(np.log(m.states["inventory"]), chi)
    assert abs(fit.slope - (-CRUDE.storage_beta)) < 4 * fit.stderr
    cy = convenience_yield(m.futures, rate=0.03, near=2, far=3)
    assert storage_regression(np.log(m.states["inventory"]), cy).slope < 0  # theory of storage


def test_seasonal_market_needs_delivery_months() -> None:
    m = simulate_market(MarketSpec("NG", GAS.params, GAS.season, start=date(2024, 6, 3),
                                   end=date(2024, 6, 28), spot0=3.0))  # fmt: skip
    assert {"month_near", "month_far"} <= set(spread(m.futures).columns)
    with pytest.raises(MisalignedDataError):
        short_factor(m.futures.drop(columns=["delivery"]), GAS.params, GAS.season)


def test_bad_input_fails_loudly() -> None:
    f = _two(100.0, 101.0)
    with pytest.raises(InvalidParameterError):
        spread(f, near=2, far=1)
    with pytest.raises(MissingValuesError):
        spread(f, near=1, far=3)
    with pytest.raises(InvalidParameterError):
        spread(_two(100.0, 101.0, 0.2, 0.2))
    with pytest.raises(MissingValuesError):
        storage_regression(pd.Series([1.0]), pd.Series([1.0]))
