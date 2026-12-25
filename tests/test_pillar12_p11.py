"""Pillar 11 forecaster for the ledger, on simulated returns (no warehouse, nothing logged)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from quant_research.forecast.records import DistributionForecast
from quant_research.studies import pillar12_p11 as p
from quant_research.vol.simulate import GarchSpec, simulate_garch

SPECS = [
    p.SeriesSpec("EUR", "DEXUSEU", "sum_log_returns", "log change of DEXUSEU"),
    p.SeriesSpec("UST10Y", "DGS10", "par_bond_sum_log_returns:10", "10-year par bond"),
    p.SeriesSpec("BROKEN", "X", "sum_log_returns", "too short to fit"),
]
NOW = datetime(2027, 1, 8, 22, tzinfo=UTC)


def returns(label: str) -> pd.Series:
    if label == "BROKEN":
        return pd.Series([0.001] * 10, index=pd.bdate_range("2026-12-01", periods=10))
    spec = GarchSpec(omega=1e-6, alpha=0.05, beta=0.9, nu=None)
    r, _ = simulate_garch(spec, 1500, np.random.default_rng(1))
    return pd.Series(r, index=pd.bdate_range(end="2027-01-08", periods=r.size))


@pytest.fixture(scope="module")
def run() -> tuple[p.Pillar11Forecaster, list]:  # type: ignore[type-arg]
    fc = p.Pillar11Forecaster(SPECS, returns)
    return fc, fc.forecasts(NOW, "abc1234")


def test_one_record_per_series_and_horizon(run: tuple) -> None:  # type: ignore[type-arg]
    fc, recs = run
    assert len(recs) == 2 * len(p.HORIZONS)
    assert [lab for lab, _ in fc.failures] == ["BROKEN"]
    ids = {r.forecast_id for r in recs}
    assert "p11-garch-n-eur-22d-2027-01-08" in ids and "p11-garch-n-ust10y-1d-2027-01-08" in ids


def test_records_settle_from_raw_series_over_the_next_h_days(run: tuple) -> None:  # type: ignore[type-arg]
    _, recs = run
    for r in recs:
        rule = r.resolution
        assert rule.observation_dates == (date(2027, 1, 8),) and rule.next_count == r.horizon.length
        assert r.data_through == date(2027, 1, 8) and r.created_at == NOW
        assert isinstance(r.payload, DistributionForecast) and r.payload.params["loc"] == 0.0
    tsy = [r for r in recs if r.target.series_id == "DGS10"]
    assert all(r.resolution.transform == "par_bond_sum_log_returns:10" for r in tsy)


def test_the_baseline_logs_under_its_own_ids() -> None:
    fc = p.Pillar11Forecaster(SPECS[:1], returns, "roll21")
    recs = fc.forecasts(NOW, "abc1234")
    assert {r.source_model for r in recs} == {"pillar11:Roll21"}
    assert "p11-roll21-eur-5d-2027-01-08" in {r.forecast_id for r in recs}
    with pytest.raises(KeyError):
        _ = p.Pillar11Forecaster(SPECS[:1], returns, "nope").model


def test_longer_horizons_get_wider_distributions(run: tuple) -> None:  # type: ignore[type-arg]
    _, recs = run
    eur = sorted((r for r in recs if r.target.series_id == "DEXUSEU"),
                 key=lambda r: r.horizon.length)  # fmt: skip
    scales = [r.payload.params["scale"] for r in eur]  # type: ignore[union-attr]
    assert scales == sorted(scales) and scales[0] > 0
