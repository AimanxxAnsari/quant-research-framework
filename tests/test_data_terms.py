"""Only public data: no vendor collectors, no third-party copyrighted FRED series (ADR-0015)."""

from __future__ import annotations

from quant_research.cli import DEFAULT_SOURCES
from quant_research.data.collectors import COLLECTORS
from quant_research.data.settings import load_settings

# FRED series whose notes carry a third-party copyright (checked 2026-12-05)
COPYRIGHTED = {"VIXCLS", "OVXCLS", "GVZCLS", "ECBDFR"}
# not used: a private benchmark (EONIA) and a rate needing a notice we do not need (SOFR)
AVOIDED = {"EONIARATE", "SOFR"}
# EIA republishes these from a vendor ("Source: Refinitiv" on EIA's spot table), ADR-0020
VENDOR_SOURCED = {"DCOILWTICO", "DCOILBRENTEU"}


def test_only_public_collectors() -> None:
    # all public domain: FRED-published series, U.S. Treasury, CFTC, EIA survey data
    assert set(COLLECTORS) == {"fred", "treasury", "cftc", "eia"} == set(DEFAULT_SOURCES)


def test_eia_collects_survey_data_only() -> None:
    # EIA's spot and futures prices are vendor and exchange data (ADR-0020); inventories are
    # EIA's own surveys
    eia = load_settings().instruments()["eia"]
    assert {m["asset_class"] for m in eia.values()} == {"inventory"}


def test_no_copyrighted_fred_series_are_configured() -> None:
    inst = load_settings().instruments()
    assert not (COPYRIGHTED | AVOIDED | VENDOR_SOURCED) & set(inst["fred"])
    assert not VENDOR_SOURCED & {s["series"] for s in inst.get("public_prices", {}).values()}


def test_every_collector_is_in_the_source_register() -> None:
    reg = load_settings().sources()
    for name in COLLECTORS:
        assert name in reg, f"{name} has no entry in config/sources.yaml"
        assert reg[name]["terms_url"].startswith("https://")


def test_par_bond_indices_are_in_maturity_order_and_collected() -> None:
    inst = load_settings().instruments()
    bonds = [s for s in inst["public_prices"].values() if s["kind"] == "par_bond"]
    maturities = [b["maturity"] for b in bonds]
    assert maturities == sorted(maturities) and len(set(maturities)) == len(maturities)
    assert {b["series"] for b in bonds} <= set(inst["fred"])
