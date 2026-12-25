"""Score the resolved forecasts in a ledger, one row per forecast (ADR-0070).

The only way in is ``Ledger.resolved_pairs(today)``, which leaves out sealed forecasts before
their opening date, and every pair is passed through ``ensure_open`` again here. So scoring
cannot reach a holdout signal early even if a later change loosened the ledger filter.

Scores per payload kind (all negatively oriented, see ``scores``):
- probability: Brier score and the 0/1 outcome (for CORP diagrams via ``calibration``);
- quantiles: mean pinball loss across the forecast's levels;
- distribution: log score, PIT and its normal score z (for ``pit.berkowitz_z``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

import numpy as np

from quant_research.forecast import scores
from quant_research.forecast.ledger import Ledger, ensure_open
from quant_research.forecast.pit import pit_normal, pit_t, z_normal, z_t
from quant_research.forecast.records import (
    DistributionForecast,
    ForecastRecord,
    ProbabilityForecast,
    QuantileForecast,
    ResolutionRecord,
)


@dataclass(frozen=True)
class ScoredForecast:
    """One resolved forecast with the scores that apply to its kind (others are None)."""

    forecast_id: str
    kind: str
    source_model: str
    value: float
    probability: float | None = None
    outcome: int | None = None
    brier: float | None = None
    pinball: float | None = None
    log_score: float | None = None
    pit: float | None = None
    pit_z: float | None = None


def score_pair(f: ForecastRecord, r: ResolutionRecord) -> ScoredForecast:
    """Scores for one forecast and its resolution."""
    p, v = f.payload, r.value
    base = ScoredForecast(f.forecast_id, p.kind, f.source_model, v)
    if isinstance(p, ProbabilityForecast):
        hit = int(p.event_happened(v))
        b = float(scores.brier([p.probability], [hit])[0])
        return replace(base, probability=p.probability, outcome=hit, brier=b)
    if isinstance(p, QuantileForecast):
        levels = zip(p.levels, p.values, strict=True)
        losses = [float(scores.pinball([v], [q], tau)[0]) for tau, q in levels]
        return replace(base, pinball=float(np.mean(losses)))
    assert isinstance(p, DistributionForecast)
    k = p.params
    if p.family == "normal":
        ls = scores.log_score_normal(v, k["loc"], k["scale"])
        u = pit_normal(v, k["loc"], k["scale"])
        z = z_normal(v, k["loc"], k["scale"])
    else:
        ls = scores.log_score_t(v, k["loc"], k["scale"], k["df"])
        u = pit_t(v, k["loc"], k["scale"], k["df"])
        z = z_t(v, k["loc"], k["scale"], k["df"])
    return replace(base, log_score=float(ls[0]), pit=float(u[0]), pit_z=float(z[0]))


def score_ledger(ledger: Ledger, today: date) -> list[ScoredForecast]:
    """Score every resolved forecast that is open on ``today``, in logging order."""
    rows = []
    for f, r in ledger.resolved_pairs(today):
        ensure_open(f, today)
        rows.append(score_pair(f, r))
    return rows
