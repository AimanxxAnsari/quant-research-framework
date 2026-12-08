"""Expiry rules against known last trading days, and the exchange holiday calendar."""

from datetime import date

import pytest

from quant_research.errors import InvalidParameterError
from quant_research.futures.calendar import (
    cl_last_trade,
    contract,
    is_business_day,
    listed,
    ng_last_trade,
)


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        (2020, 5, date(2020, 4, 21)),  # the 25th was a Saturday: 4 business days before
        (2024, 1, date(2023, 12, 19)),  # the 25th was Christmas Day
        (2024, 2, date(2024, 1, 22)),  # the 25th was a Thursday: 3 business days before
        (2025, 5, date(2025, 4, 22)),
    ],
)
def test_crude_last_trading_days(year: int, month: int, expected: date) -> None:
    assert cl_last_trade(year, month) == expected


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        (2020, 5, date(2020, 4, 28)),
        (2024, 1, date(2023, 12, 27)),
        (2024, 4, date(2024, 3, 26)),  # 29 March 2024 was Good Friday
    ],
)
def test_natural_gas_last_trading_days(year: int, month: int, expected: date) -> None:
    assert ng_last_trade(year, month) == expected


def test_holidays_and_observance() -> None:
    assert not is_business_day(date(2024, 3, 29))  # Good Friday
    assert not is_business_day(date(2022, 6, 20))  # Juneteenth, a Sunday, observed Monday
    assert is_business_day(date(2021, 6, 18))  # before Juneteenth became a market holiday
    assert is_business_day(date(2021, 12, 31))  # a Saturday New Year's Day is not moved back
    assert not is_business_day(date(2012, 10, 29))  # Hurricane Sandy
    assert not is_business_day(date(2026, 12, 25)) and not is_business_day(date(2026, 12, 26))


def test_listed_contracts_roll_past_expiry() -> None:
    on_expiry = listed("CL", date(2020, 4, 21), 2)
    assert [c.code for c in on_expiry] == ["CLK2020", "CLM2020"]  # still trades on its last day
    after = listed("CL", date(2020, 4, 22), 2)
    assert [c.code for c in after] == ["CLM2020", "CLN2020"]
    assert len({c.code for c in listed("NG", date(2024, 1, 2), 12)}) == 12


def test_bad_input_fails_loudly() -> None:
    with pytest.raises(InvalidParameterError):
        contract("XX", 2024, 1)
    with pytest.raises(InvalidParameterError):
        cl_last_trade(2024, 13)
    with pytest.raises(InvalidParameterError):
        listed("CL", date(2024, 1, 2), 0)
