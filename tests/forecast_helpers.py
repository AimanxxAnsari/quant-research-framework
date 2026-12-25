"""Synthetic forecast and resolution records for the Pillar 12 tests. No real forecasts."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from quant_research.forecast.records import (
    ForecastRecord,
    Horizon,
    ProbabilityForecast,
    ResolutionRecord,
    ResolutionRule,
    Target,
)

T0 = datetime(2027, 1, 4, 12, 0, tzinfo=UTC)
SHA = "ab" * 32


def make_forecast(fid: str = "f1", *, at: datetime = T0, opens_on: date | None = None,
                  payload: object = None) -> ForecastRecord:  # fmt: skip
    return ForecastRecord(
        forecast_id=fid,
        created_at=at,
        data_through=at.date() - timedelta(days=1),
        source_model="synthetic-model",
        source_commit="abc1234",
        target=Target("CPI_YOY", "US CPI, percent change from a year earlier", "percent"),
        horizon=Horizon(1, "month"),
        resolution=ResolutionRule("fred", "CPIAUCSL", date(2027, 1, 1), date(2027, 2, 10)),
        payload=payload or ProbabilityForecast(">=", 3.0, 0.4),  # type: ignore[arg-type]
        opens_on=opens_on,
    )


def make_resolution(fid: str = "f1", *, at: datetime | None = None, value: float = 3.1,
                    seen: datetime | None = None) -> ResolutionRecord:  # fmt: skip
    at = at or datetime(2027, 2, 12, 9, 0, tzinfo=UTC)
    return ResolutionRecord(fid, at, date(2027, 1, 1), value, "fred", "CPIAUCSL",
                            seen or at - timedelta(hours=1), SHA)  # fmt: skip
