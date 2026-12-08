"""The roll engine: a hand-worked example and the reconciliation on a simulated market."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.futures.calendar import business_day_before
from quant_research.futures.roll import continuous, reconcile, roll_dates, roll_schedule
from quant_research.futures.simulate import CRUDE, GAS, MarketSpec, simulate_market


def _hand() -> pd.DataFrame:
    # A expires on Wed 10 Jan 2024; with days_before=1 we roll at the close of Tue 9 Jan.
    days = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11"])
    a = [100.0, 102.0, 101.0, 103.0, np.nan]
    b = [104.0, 105.0, 106.0, 107.0, 110.0]
    rows = [(d, "A", date(2024, 1, 10), p) for d, p in zip(days, a, strict=True) if not np.isnan(p)]
    rows += [(d, "B", date(2024, 2, 9), p) for d, p in zip(days, b, strict=True)]
    return pd.DataFrame(rows, columns=["date", "contract", "last_trade", "price"])


def test_hand_worked_example() -> None:
    c = continuous(_hand(), position=1, days_before=1)
    t = c.table
    assert list(t["held"]) == ["A", "A", "B", "B", "B"]
    assert list(t["unadjusted"]) == [100, 102, 106, 107, 110]
    # P&L: A from 100 to 102, A 102 to 101 (the roll day), then B 106 to 107 and 107 to 110
    assert list(t["pnl"].iloc[1:]) == [2.0, -1.0, 1.0, 3.0]
    # Panama: before the roll everything moves up by the gap 106 - 101 = 5
    assert list(t["panama"]) == [105, 107, 106, 107, 110]
    # ratio: earlier values scaled by 106 / 101
    assert t["ratio"].iloc[0] == pytest.approx(100 * 106 / 101)
    assert t["return_index"].iloc[-1] == pytest.approx(
        102 / 100 * 101 / 102 * 107 / 106 * 110 / 107
    )
    assert roll_dates(c) == [date(2024, 1, 9)]


@pytest.mark.parametrize("spec", [CRUDE, GAS])
@pytest.mark.parametrize(("position", "days_before"), [(1, 5), (2, 0), (3, 10)])
def test_stitched_series_reconcile_with_contract_pnl(spec: MarketSpec, position: int,
                                                     days_before: int) -> None:  # fmt: skip
    m = simulate_market(MarketSpec(spec.root, spec.params, spec.season, start=date(2018, 1, 2),
                                   end=date(2020, 12, 31), spot0=spec.spot0))  # fmt: skip
    c = continuous(m.futures, position, days_before)
    gaps = reconcile(c)
    assert gaps["panama_vs_pnl"] < 1e-8 and gaps["ratio_vs_index"] < 1e-10
    assert c.table["roll"].sum() >= 30  # about one roll a month over three years
    assert c.table["panama"].iloc[-1] == pytest.approx(c.table["unadjusted"].iloc[-1])


def test_never_holds_a_contract_into_its_roll_window() -> None:
    m = simulate_market(
        MarketSpec("CL", CRUDE.params, start=date(2020, 1, 2), end=date(2020, 12, 31))
    )
    held = roll_schedule(m.futures, 1, 5)
    lt = m.futures.drop_duplicates("contract").set_index("contract")["last_trade"]
    for d, c in held.items():
        assert pd.Timestamp(d).date() < business_day_before(lt[c], 5)


def test_unadjusted_minus_pnl_is_the_sum_of_roll_gaps() -> None:
    t = continuous(_hand(), 1, 1).table
    change = t["unadjusted"].iloc[-1] - t["unadjusted"].iloc[0]
    assert change - t["pnl"].iloc[1:].sum() == pytest.approx(106 - 101)


def test_bad_input_fails_loudly() -> None:
    f = _hand()
    with pytest.raises(InvalidParameterError):
        roll_schedule(f, position=0)
    with pytest.raises(MisalignedDataError):
        continuous(f.drop(columns=["last_trade"]))
    neg = f.copy()
    neg.loc[0, "price"] = -1.0
    with pytest.raises(InvalidParameterError):
        continuous(neg)
    with pytest.raises(MissingValuesError):
        continuous(f[f["contract"] == "A"], days_before=1)  # nothing to roll into
