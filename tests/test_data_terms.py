"""Only public data: no vendor collectors, no third-party copyrighted FRED series (ADR-0015)."""

from __future__ import annotations

import pytest

from quant_research.cli import DEFAULT_SOURCES, main
from quant_research.data.collectors import COLLECTORS
from quant_research.data.settings import load_settings
from quant_research.errors import DataNotFoundError

# FRED series whose notes carry a third-party copyright (checked 2026-12-05)
COPYRIGHTED = {"VIXCLS", "OVXCLS", "GVZCLS", "ECBDFR"}
# not used: a private benchmark (EONIA) and a rate needing a notice we do not need (SOFR)
AVOIDED = {"EONIARATE", "SOFR"}


def test_only_public_collectors() -> None:
    assert set(COLLECTORS) == {"fred", "treasury"} == set(DEFAULT_SOURCES)


def test_no_copyrighted_fred_series_are_configured() -> None:
    assert not (COPYRIGHTED | AVOIDED) & set(load_settings().instruments()["fred"])


@pytest.mark.parametrize("name", ["pillar2", "pillar4"])
def test_studies_that_need_prices_refuse_without_a_price_source(name: str) -> None:
    with pytest.raises(DataNotFoundError):
        main(["study", name])
