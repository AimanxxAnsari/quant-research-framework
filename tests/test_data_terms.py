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
    assert set(COLLECTORS) == {"fred", "treasury"} == set(DEFAULT_SOURCES)


def test_no_copyrighted_fred_series_are_configured() -> None:
    inst = load_settings().instruments()
    assert not (COPYRIGHTED | AVOIDED | VENDOR_SOURCED) & set(inst["fred"])
    assert not VENDOR_SOURCED & {s["series"] for s in inst.get("public_prices", {}).values()}
