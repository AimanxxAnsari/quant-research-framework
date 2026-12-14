"""Plumbing for parallel work: study discovery and per-pillar config files (ADR-0090)."""

from __future__ import annotations

from pathlib import Path

import pytest

from quant_research.data.settings import load_settings, merge_instruments
from quant_research.errors import ConfigError
from quant_research.studies import registry

EXPECTED = {
    "futures",
    "pillar2",
    "pillar5",
    "pillar6",
    "pillar6-holdout",
    "pillar6-real",
    "pillar6-report",
    "positioning",
    "prices",
}


def test_every_existing_study_is_discovered() -> None:
    # a subset check, so a worker adding a study does not have to edit this shared file
    assert EXPECTED <= set(registry.discover())


def test_runner_returns_the_module_run_function() -> None:
    from quant_research.studies import public_prices

    assert registry.runner("prices") is public_prices.run
    with pytest.raises(ConfigError, match="unknown study"):
        registry.runner("nope")


def test_discovery_reads_names_without_importing(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text('import does_not_exist\nSTUDY_NAME = "alpha"\n')
    (tmp_path / "b.py").write_text("x = 1\n")
    (tmp_path / "c.py").write_text("STUDY_NAME = 3\n")  # not a string: ignored
    assert registry.discover(tmp_path) == {"alpha": "a"}


def test_duplicate_study_names_are_refused(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text('STUDY_NAME = "same"\n')
    (tmp_path / "b.py").write_text('STUDY_NAME = "same"\n')
    with pytest.raises(ConfigError, match="declared by"):
        registry.discover(tmp_path)


def test_extra_files_add_series_and_sections() -> None:
    base = {"fred": {"DGS10": {"name": "10y"}}, "treasury": {"nominal_from_year": 1990}}
    extra = {"fred": {"DGS1": {"name": "1y"}}, "trend": {"lookbacks": [21, 63]}}
    out = merge_instruments(base, [("pillar7.yaml", extra)])
    assert set(out["fred"]) == {"DGS10", "DGS1"} and out["trend"] == {"lookbacks": [21, 63]}
    assert set(base["fred"]) == {"DGS10"}  # the base mapping is not modified


@pytest.mark.parametrize(
    "extra",
    [{"fred": {"DGS10": {"name": "again"}}}, {"treasury": 5}, ["not", "a", "mapping"]],
)
def test_conflicting_extra_files_are_refused(extra: object) -> None:
    base = {"fred": {"DGS10": {}}, "treasury": {"nominal_from_year": 1990}}
    with pytest.raises(ConfigError):
        merge_instruments(base, [("x.yaml", extra)])  # type: ignore[list-item]


def test_repo_config_loads_with_the_extra_folder() -> None:
    inst = load_settings().instruments()
    assert "DGS10" in inst["fred"] and "public_prices" in inst
