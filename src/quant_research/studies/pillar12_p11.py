"""Pillar 11 volatility forecasts for the Pillar 12 ledger (step 12.3, ADR-0074).

Each weekly run fits two Pillar 11 models to every series' full history of daily log returns up
to the last published day: GARCH(1,1) with normal errors (the Pillar 11 reference model) and
the 21-day mean of squared returns (the naive baseline it must beat). It logs one forecast per
model, series and horizon: the h-day log return is N(0, V_h), with V_h the model's forecast of the
sum of squared daily log returns (ADR-0061). That makes the variance forecast a full
distribution, scored by the log score and the PIT (ADR-0072).

How each target is settled from raw data (ADR-0074):
- FX: the log change of the H.10 series as published (for example DEXUSEU, USD per EUR, or
  DEXJPUS, JPY per USD) over the origin and the next h published fixings. The sign depends on
  the quote, but for a zero-mean normal forecast the log score is the same either way and the
  PIT only flips to 1 - u.
- Treasuries: the par-bond index return of ADR-0017, recomputed from the raw H.15 yields
  (DGS2 ... DGS30) at their own first release, with transform ``par_bond_sum_log_returns:M``.

The registered choices (model, series, horizons) are fixed by the Pillar 12 pre-registration;
``qrf ledger log`` refuses to write before that is tagged.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from quant_research.data.settings import Settings
from quant_research.errors import QuantResearchError
from quant_research.forecast.records import (
    DistributionForecast,
    ForecastRecord,
    Horizon,
    ResolutionRule,
    Target,
)
from quant_research.vol.base import VolatilityModel
from quant_research.vol.baselines import RollingMean
from quant_research.vol.garch import Garch

log = logging.getLogger(__name__)

MODELS: dict[str, VolatilityModel] = {
    "garch-n": Garch(kind="garch", dist="normal"),
    "roll21": RollingMean(window=21),
}
HORIZONS = (1, 5, 22)
RAW_SOURCE = "fred"

ReturnsProvider = Callable[[str], pd.Series]


@dataclass(frozen=True)
class SeriesSpec:
    """One logged series: its Pillar 11 label and how its target is settled from raw data."""

    label: str
    dataset: str  # raw FRED series id
    transform: str
    definition: str


def series_specs(settings: Settings) -> list[SeriesSpec]:
    """The 16 Pillar 11 series with their raw settlement series (pre-registration)."""
    from quant_research.backtest.data import fx_series_ids
    from quant_research.studies import pillar11_real_data as p11

    fx_ids = fx_series_ids(settings)
    specs = [
        SeriesSpec(
            c,
            fx_ids[c],
            "sum_log_returns",
            f"log change of {fx_ids[c]} (H.10, as quoted) from the origin over the next "
            "h published fixings",
        )  # fmt: skip
        for c in p11.FX_START
    ]
    for m in p11.MATURITIES:
        specs.append(
            SeriesSpec(
                p11.BOND_LABEL[m],
                p11.YIELD_ID[m],
                f"par_bond_sum_log_returns:{m}",
                f"log return of the {m}-year constant-maturity par bond (ADR-0017), "
                f"from raw DGS{m} yields, over the next h published days",
            )  # fmt: skip
        )
    return specs


@dataclass
class Pillar11Forecaster:
    """One model's variance forecasts as normal distributions of the h-day log return."""

    specs: Sequence[SeriesSpec]
    returns: ReturnsProvider
    model_tag: str = "garch-n"
    horizons: Sequence[int] = HORIZONS
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"pillar11 {self.model.name}"

    @property
    def model(self) -> VolatilityModel:
        return MODELS[self.model_tag]

    def _one(self, spec: SeriesSpec, created_at: datetime, commit: str) -> list[ForecastRecord]:
        r = self.returns(spec.label).dropna()
        origin = pd.Timestamp(r.index[-1]).date()
        x = r.to_numpy(dtype=float)
        v = self.model.fit(x).forecast(x, x.size - 1, list(self.horizons))[0]
        out = []
        for h, var in zip(self.horizons, v, strict=True):
            if not (math.isfinite(var) and var > 0):
                raise QuantResearchError(f"{spec.label}: variance forecast {var!r} at h={h}")
            out.append(ForecastRecord(
                forecast_id=f"p11-{self.model_tag}-{spec.label.lower()}-{h}d-{origin.isoformat()}",
                created_at=created_at,
                data_through=origin,
                source_model=f"pillar11:{self.model.name}",
                source_commit=commit,
                target=Target(spec.dataset, spec.definition, "log return, decimal"),
                horizon=Horizon(h, "business_day"),
                resolution=ResolutionRule(RAW_SOURCE, spec.dataset, (origin,),
                                          origin + timedelta(days=h), spec.transform,
                                          next_count=h),
                payload=DistributionForecast("normal", {"loc": 0.0,
                                                        "scale": float(np.sqrt(var))}),
            ))  # fmt: skip
        return out

    def forecasts(self, created_at: datetime, source_commit: str) -> list[ForecastRecord]:
        """One record per series and horizon; a series whose fit fails is skipped and listed."""
        self.failures = []
        records: list[ForecastRecord] = []
        for spec in self.specs:
            try:
                records += self._one(spec, created_at, source_commit)
            except QuantResearchError as exc:
                log.warning("%s: no forecast logged (%s)", spec.label, exc)
                self.failures.append((spec.label, str(exc)))
        return records


def from_settings(settings: Settings) -> list[Pillar11Forecaster]:
    """The registered forecasters (one per model), reading returns from the warehouse."""
    from quant_research.studies import pillar11_real_data as p11

    def returns(label: str) -> pd.Series:
        return p11.forecast_returns(settings, label)

    specs = series_specs(settings)
    return [Pillar11Forecaster(specs, returns, tag) for tag in MODELS]
