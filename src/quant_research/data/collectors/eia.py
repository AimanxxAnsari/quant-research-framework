"""EIA weekly inventories from EIA's own surveys (public domain, credited "Source: U.S. Energy
Information Administration").

EIA publishes each series as a spreadsheet that needs no API key:
``https://www.eia.gov/dnav/<path>/hist_xls/<series>w.xls`` with a "Data 1" sheet (three header
rows, then week-ending date and value). Only survey data are configured here: never EIA's spot
or futures prices, which come from a vendor and an exchange (ADR-0020).
"""

from __future__ import annotations

import io

import pandas as pd

from quant_research.data.http import get
from quant_research.data.raw_store import RawStore, Snapshot
from quant_research.data.settings import Settings
from quant_research.errors import DataIntegrityError

SOURCE = "eia"
URL = "https://www.eia.gov/dnav/{path}/hist_xls/{series}w.xls"


def fetch(store: RawStore, settings: Settings, series: list[str] | None = None) -> list[Snapshot]:
    meta = settings.instruments()["eia"]
    snaps = []
    for sid in series or list(meta):
        r = get(URL.format(path=meta[sid]["path"], series=sid))
        snaps.append(store.save(SOURCE, sid, r.content, url=r.url, ext="xls"))
    return snaps


def tidy(sheet: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """The "Data 1" sheet (read without a header) as series_id, date, value."""
    if sheet.shape[1] < 2 or str(sheet.iloc[1, 1]).strip() != dataset:
        raise DataIntegrityError(f"eia {dataset}: unexpected sheet layout or series key")
    body = sheet.iloc[3:, :2].copy()
    body.columns = ["date", "value"]
    body["value"] = pd.to_numeric(body["value"], errors="coerce")
    body = body.dropna(subset=["value"])
    return pd.DataFrame(
        {
            "series_id": dataset,
            "date": pd.to_datetime(body["date"]),
            "value": body["value"].astype(float),
        }
    ).reset_index(drop=True)


def parse(payload: bytes, dataset: str) -> pd.DataFrame:
    sheet = pd.read_excel(io.BytesIO(payload), sheet_name="Data 1", header=None, engine="calamine")
    return tidy(sheet, dataset)
