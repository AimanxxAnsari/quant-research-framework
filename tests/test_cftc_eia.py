"""CFTC and EIA collectors: parsing, the open-interest identity and release dating."""

import json

import numpy as np
import pandas as pd
import pytest

from quant_research.data import access
from quant_research.data.collectors import cftc, eia
from quant_research.data.quality import check_positions_add_up
from quant_research.data.settings import load_settings
from quant_research.errors import DataIntegrityError, DataNotFoundError


def _report(date: str, oi: float, mm_long: float) -> dict:
    row = {cftc.DATE: f"{date}T00:00:00.000", "cftc_contract_market_code": "067651"}
    row.update({f: "0" for f in cftc.FIELDS})
    row["open_interest_all"] = str(oi)
    row["m_money_positions_long_all"] = str(mm_long)
    row["prod_merc_positions_long"] = str(oi - mm_long)  # long side sums to open interest
    row["prod_merc_positions_short"] = str(oi)  # short side too
    return row


def test_cftc_parse_names_and_values() -> None:
    payload = json.dumps([_report("2024-01-02", 1000, 300), _report("2024-01-09", 1100, 350)])
    df = cftc.parse(payload.encode(), "CL")
    mm = df[df["series_id"] == "COT_CL_MM_LONG"].set_index("date")["value"]
    assert mm.to_dict() == {pd.Timestamp("2024-01-02"): 300.0, pd.Timestamp("2024-01-09"): 350.0}
    assert df["series_id"].nunique() == len(cftc.FIELDS)
    with pytest.raises(DataIntegrityError):
        cftc.parse(json.dumps([{cftc.DATE: "2024-01-02T00:00:00.000"}]).encode(), "CL")


def test_open_interest_identity_catches_a_bad_report() -> None:
    settings = load_settings()
    payload = json.dumps([_report("2024-01-02", 1000, 300), _report("2024-01-09", 1100, 350)])
    obs = cftc.parse(payload.encode(), "CL")
    assert all(r["status"] == "PASS" for r in check_positions_add_up(obs, settings))
    obs.loc[(obs["series_id"] == "COT_CL_MM_LONG") & (obs["date"] == "2024-01-09"), "value"] = 999
    status = {r["subject"]: r["status"] for r in check_positions_add_up(obs, settings)}
    assert status["COT_CL long"] == "FAIL" and status["COT_CL short"] == "PASS"


def _sheet(key: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Back to Contents", "Data 1: something"],
            ["Sourcekey", key],
            ["Date", "Weekly something"],
            [pd.Timestamp("2024-01-05"), 430000],
            [pd.Timestamp("2024-01-12"), np.nan],
            [pd.Timestamp("2024-01-19"), 428500],
        ]
    )


def test_eia_sheet_is_tidied_and_checked() -> None:
    df = eia.tidy(_sheet("WCESTUS1"), "WCESTUS1")
    assert df["value"].tolist() == [430000.0, 428500.0]  # the blank week is dropped
    with pytest.raises(DataIntegrityError):
        eia.tidy(_sheet("OTHER"), "WCESTUS1")


def test_released_moves_values_to_their_publication_dates(monkeypatch) -> None:
    settings = load_settings()

    def fake_series(_settings, ids, start=None):
        return pd.DataFrame({ids[0]: [1.0]}, index=pd.DatetimeIndex(["2024-01-02"]))

    monkeypatch.setattr(access, "series", fake_series)
    out = access.released(settings, ["COT_CL_MM_LONG"])
    assert out.index[0] == pd.Timestamp("2024-01-05")  # Tuesday positions, published Friday
    out = access.released(settings, ["WCESTUS1"])
    assert out.index[0] == pd.Timestamp("2024-01-07")  # +5 days
    with pytest.raises(DataNotFoundError):
        access.released(settings, ["DGS10"])
