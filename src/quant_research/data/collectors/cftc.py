"""CFTC Commitments of Traders, disaggregated futures-only report (public domain, credited).

One JSON payload per configured market from the CFTC's public reporting API (no key):
``publicreporting.cftc.gov/resource/72hh-3qpy.json``, filtered by contract market code. Positions
are as of Tuesday and published the following Friday (``release_lag_days`` in the config).

Series ids are ``COT_<root>_<field>``, e.g. ``COT_CL_MM_LONG``. In every report each side (long
and short) of the reportable categories, spreads and non-reportable positions sums to open
interest; the quality checks test that identity.
"""

from __future__ import annotations

import json

import pandas as pd

from quant_research.data.http import get
from quant_research.data.raw_store import RawStore, Snapshot
from quant_research.data.settings import Settings
from quant_research.errors import DataIntegrityError

SOURCE = "cftc"
URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
DATE = "report_date_as_yyyy_mm_dd"
FIELDS = {  # API field -> short name (the API's own spellings, including its double underscore)
    "open_interest_all": "OI",
    "prod_merc_positions_long": "PM_LONG",
    "prod_merc_positions_short": "PM_SHORT",
    "swap_positions_long_all": "SWAP_LONG",
    "swap__positions_short_all": "SWAP_SHORT",
    "swap__positions_spread_all": "SWAP_SPREAD",
    "m_money_positions_long_all": "MM_LONG",
    "m_money_positions_short_all": "MM_SHORT",
    "m_money_positions_spread": "MM_SPREAD",
    "other_rept_positions_long": "OTHER_LONG",
    "other_rept_positions_short": "OTHER_SHORT",
    "other_rept_positions_spread": "OTHER_SPREAD",
    "nonrept_positions_long_all": "NONREPT_LONG",
    "nonrept_positions_short_all": "NONREPT_SHORT",
}
LONG_SIDE = ("PM_LONG", "SWAP_LONG", "SWAP_SPREAD", "MM_LONG", "MM_SPREAD", "OTHER_LONG",
             "OTHER_SPREAD", "NONREPT_LONG")  # fmt: skip
SHORT_SIDE = ("PM_SHORT", "SWAP_SHORT", "SWAP_SPREAD", "MM_SHORT", "MM_SPREAD", "OTHER_SHORT",
              "OTHER_SPREAD", "NONREPT_SHORT")  # fmt: skip


def fetch(store: RawStore, settings: Settings, roots: list[str] | None = None) -> list[Snapshot]:
    markets = settings.instruments()["cftc"]
    snaps = []
    for root in roots or list(markets):
        code = markets[root]["code"]
        params = {
            "$select": ",".join([DATE, "cftc_contract_market_code", *FIELDS]),
            "$where": f"cftc_contract_market_code='{code}'",
            "$order": f"{DATE} ASC",
            "$limit": "50000",
        }
        r = get(URL, params=params)
        snaps.append(store.save(SOURCE, root, r.content, url=r.url, ext="json"))
    return snaps


def parse(payload: bytes, dataset: str) -> pd.DataFrame:
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise DataIntegrityError(f"cftc {dataset}: expected a list of reports")
    df = pd.DataFrame(rows)
    missing = [c for c in (DATE, *FIELDS) if c not in df.columns]
    if rows and missing:
        raise DataIntegrityError(f"cftc {dataset}: fields missing {missing}")
    if df.empty:
        return pd.DataFrame(columns=["series_id", "date", "value"])
    long = df.melt(id_vars=[DATE], value_vars=list(FIELDS), var_name="field", value_name="value")
    return pd.DataFrame(
        {
            "series_id": "COT_" + dataset + "_" + long["field"].map(FIELDS),
            "date": pd.to_datetime(long[DATE].str[:10], format="%Y-%m-%d"),
            "value": pd.to_numeric(long["value"], errors="raise").astype(float),
        }
    ).reset_index(drop=True)
