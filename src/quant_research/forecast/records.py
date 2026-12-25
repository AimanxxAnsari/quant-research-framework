"""What one forecast and one resolution look like (ADR-0071).

Every record is an immutable dataclass with a ``to_dict`` that gives plain JSON types and a
matching ``from_dict``. Validation happens in ``__post_init__``, so a bad record can never be
built, let alone logged.

Conventions:
- Times are timezone-aware UTC (``datetime`` with a zero offset), written as ISO 8601.
- Dates (``data_through``, ``observation_date``, ``resolve_after``, ``opens_on``) are calendar
  dates, written ``YYYY-MM-DD``.
- Values are in the target's own units, stated in ``Target.units`` (for example "percent" or
  "sum of squared daily log returns, decimal").
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

from quant_research.forecast.errors import InvalidForecastError

JsonDict = dict[str, Any]

Operator = Literal[">=", ">", "<=", "<"]
OPERATORS: tuple[Operator, ...] = (">=", ">", "<=", "<")
HorizonUnit = Literal["day", "business_day", "week", "month"]
HORIZON_UNITS: tuple[HorizonUnit, ...] = ("day", "business_day", "week", "month")
FAMILY_PARAMS: dict[str, tuple[str, ...]] = {
    "normal": ("loc", "scale"),
    "student_t": ("loc", "scale", "df"),
}
_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _need_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise InvalidForecastError(f"{name} must be a non-empty string, got {value!r}")


def _need_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InvalidForecastError(f"{name} must be a finite number, got {value!r}")


def need_utc(name: str, value: datetime) -> None:
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise InvalidForecastError(f"{name} must be a timezone-aware UTC datetime, got {value!r}")


def _need_date(name: str, value: date) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise InvalidForecastError(f"{name} must be a date (not a datetime), got {value!r}")


def _need_sha256(name: str, value: str) -> None:
    if not isinstance(value, str) or not _SHA256.match(value):
        raise InvalidForecastError(f"{name} must be 64 lower-case hex characters")


def utc_text(value: datetime) -> str:
    """ISO 8601 text for a UTC time, always with microseconds so the text is unique."""
    return value.isoformat(timespec="microseconds")


def parse_utc(text: str) -> datetime:
    """Inverse of ``utc_text``; refuses times without a zero UTC offset."""
    value = datetime.fromisoformat(text)
    need_utc("time", value)
    return value


@dataclass(frozen=True)
class Target:
    """The quantity being forecast.

    ``series_id`` names the series in the warehouse, ``definition`` says in plain words how the
    value is computed from it, and ``units`` says what the number means.
    """

    series_id: str
    definition: str
    units: str

    def __post_init__(self) -> None:
        for name in ("series_id", "definition", "units"):
            _need_text(name, getattr(self, name))

    def to_dict(self) -> JsonDict:
        return {"series_id": self.series_id, "definition": self.definition, "units": self.units}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Target:
        return cls(d["series_id"], d["definition"], d["units"])


@dataclass(frozen=True)
class Horizon:
    """How far ahead the forecast looks, for example 5 business days or 1 month."""

    length: int
    unit: HorizonUnit

    def __post_init__(self) -> None:
        if isinstance(self.length, bool) or not isinstance(self.length, int) or self.length < 1:
            raise InvalidForecastError(f"horizon length must be a positive int: {self.length!r}")
        if self.unit not in HORIZON_UNITS:
            raise InvalidForecastError(f"horizon unit must be one of {HORIZON_UNITS}")

    def to_dict(self) -> JsonDict:
        return {"length": self.length, "unit": self.unit}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Horizon:
        return cls(d["length"], d["unit"])


@dataclass(frozen=True)
class ResolutionRule:
    """How and when the outcome is read.

    The only rule today is ``first_published``: the value for ``observation_date`` in the
    earliest raw-store snapshot of ``source``/``dataset`` that contains it (ADR-0070). Nobody may
    resolve before ``resolve_after``, the first day the value can exist.
    """

    source: str
    dataset: str
    observation_date: date
    resolve_after: date
    kind: Literal["first_published"] = "first_published"

    def __post_init__(self) -> None:
        _need_text("source", self.source)
        _need_text("dataset", self.dataset)
        _need_date("observation_date", self.observation_date)
        _need_date("resolve_after", self.resolve_after)
        if self.kind != "first_published":
            raise InvalidForecastError(f"unknown resolution rule {self.kind!r}")
        if self.resolve_after < self.observation_date:
            raise InvalidForecastError("resolve_after is before the observation date")

    def to_dict(self) -> JsonDict:
        return {
            "kind": self.kind,
            "source": self.source,
            "dataset": self.dataset,
            "observation_date": self.observation_date.isoformat(),
            "resolve_after": self.resolve_after.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ResolutionRule:
        return cls(
            d["source"],
            d["dataset"],
            date.fromisoformat(d["observation_date"]),
            date.fromisoformat(d["resolve_after"]),
            d["kind"],
        )


@dataclass(frozen=True)
class ProbabilityForecast:
    """P(value ``operator`` ``threshold``) = ``probability``, for a yes or no event."""

    operator: Operator
    threshold: float
    probability: float
    kind: Literal["probability"] = "probability"

    def __post_init__(self) -> None:
        if self.operator not in OPERATORS:
            raise InvalidForecastError(f"operator must be one of {OPERATORS}")
        _need_finite("threshold", self.threshold)
        _need_finite("probability", self.probability)
        if not 0.0 <= self.probability <= 1.0:
            raise InvalidForecastError(f"probability must be in [0, 1], got {self.probability}")

    def event_happened(self, value: float) -> bool:
        """Whether the observed value makes the event true."""
        _need_finite("value", value)
        t = self.threshold
        ops = {">=": value >= t, ">": value > t, "<=": value <= t, "<": value < t}
        return ops[self.operator]

    def to_dict(self) -> JsonDict:
        return {
            "kind": self.kind,
            "operator": self.operator,
            "threshold": float(self.threshold),
            "probability": float(self.probability),
        }


@dataclass(frozen=True)
class QuantileForecast:
    """Quantiles of the value: ``values[i]`` is the forecast ``levels[i]`` quantile."""

    levels: tuple[float, ...]
    values: tuple[float, ...]
    kind: Literal["quantiles"] = "quantiles"

    def __post_init__(self) -> None:
        if len(self.levels) == 0 or len(self.levels) != len(self.values):
            raise InvalidForecastError("need one value per quantile level, at least one")
        for x in (*self.levels, *self.values):
            _need_finite("quantile level or value", x)
        if not all(0.0 < q < 1.0 for q in self.levels):
            raise InvalidForecastError("quantile levels must lie strictly inside (0, 1)")
        if any(b <= a for a, b in zip(self.levels, self.levels[1:], strict=False)):
            raise InvalidForecastError("quantile levels must be strictly increasing")
        if any(b < a for a, b in zip(self.values, self.values[1:], strict=False)):
            raise InvalidForecastError("quantile values must not decrease (quantiles crossed)")

    def to_dict(self) -> JsonDict:
        return {
            "kind": self.kind,
            "levels": [float(x) for x in self.levels],
            "values": [float(x) for x in self.values],
        }


@dataclass(frozen=True)
class DistributionForecast:
    """A full predictive distribution from a short whitelist of families.

    ``normal``: loc, scale > 0. ``student_t``: loc, scale > 0, df > 2 (so the variance exists);
    scale is the t scale parameter, not the standard deviation.
    """

    family: str
    params: Mapping[str, float] = field(default_factory=dict)
    kind: Literal["distribution"] = "distribution"

    def __post_init__(self) -> None:
        if self.family not in FAMILY_PARAMS:
            raise InvalidForecastError(f"family must be one of {sorted(FAMILY_PARAMS)}")
        if set(self.params) != set(FAMILY_PARAMS[self.family]):
            raise InvalidForecastError(
                f"{self.family} needs exactly the parameters {FAMILY_PARAMS[self.family]}"
            )
        for name, v in self.params.items():
            _need_finite(name, v)
        if self.params["scale"] <= 0:
            raise InvalidForecastError("scale must be positive")
        if self.family == "student_t" and self.params["df"] <= 2:
            raise InvalidForecastError("student_t needs df > 2")
        object.__setattr__(self, "params", dict(sorted(self.params.items())))

    def to_dict(self) -> JsonDict:
        return {
            "kind": self.kind,
            "family": self.family,
            "params": {k: float(v) for k, v in self.params.items()},
        }


Payload = ProbabilityForecast | QuantileForecast | DistributionForecast


def payload_from_dict(d: Mapping[str, Any]) -> Payload:
    """Rebuild a payload from its ``to_dict`` form."""
    kind = d.get("kind")
    if kind == "probability":
        return ProbabilityForecast(d["operator"], d["threshold"], d["probability"])
    if kind == "quantiles":
        return QuantileForecast(tuple(d["levels"]), tuple(d["values"]))
    if kind == "distribution":
        return DistributionForecast(d["family"], dict(d["params"]))
    raise InvalidForecastError(f"unknown forecast payload kind {kind!r}")


@dataclass(frozen=True)
class ForecastRecord:
    """One dated forecast, logged when it is made and never edited.

    ``opens_on`` marks a sealed entry (a signal inside a pre-registered holdout): it may be
    logged at once but is never resolved or scored before that date.
    """

    forecast_id: str
    created_at: datetime
    data_through: date
    source_model: str
    source_commit: str
    target: Target
    horizon: Horizon
    resolution: ResolutionRule
    payload: Payload
    opens_on: date | None = None

    def __post_init__(self) -> None:
        _need_text("forecast_id", self.forecast_id)
        need_utc("created_at", self.created_at)
        _need_date("data_through", self.data_through)
        _need_text("source_model", self.source_model)
        if not isinstance(self.source_commit, str) or not _COMMIT.match(self.source_commit):
            raise InvalidForecastError("source_commit must be a 7 to 40 character hex git hash")
        if self.data_through > self.created_at.date():
            raise InvalidForecastError("data_through is after the forecast was made")
        # No check of observation_date against data_through: a monthly CPI print is dated the
        # first of its month, long before it is published. Resolution checks instead that the
        # value was first seen after the forecast was made.
        if self.opens_on is not None:
            _need_date("opens_on", self.opens_on)

    @property
    def sealed(self) -> bool:
        return self.opens_on is not None

    def to_dict(self) -> JsonDict:
        return {
            "forecast_id": self.forecast_id,
            "created_at": utc_text(self.created_at),
            "data_through": self.data_through.isoformat(),
            "source_model": self.source_model,
            "source_commit": self.source_commit,
            "target": self.target.to_dict(),
            "horizon": self.horizon.to_dict(),
            "resolution": self.resolution.to_dict(),
            "payload": self.payload.to_dict(),
            "opens_on": None if self.opens_on is None else self.opens_on.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ForecastRecord:
        opens = d["opens_on"]
        return cls(
            forecast_id=d["forecast_id"],
            created_at=parse_utc(d["created_at"]),
            data_through=date.fromisoformat(d["data_through"]),
            source_model=d["source_model"],
            source_commit=d["source_commit"],
            target=Target.from_dict(d["target"]),
            horizon=Horizon.from_dict(d["horizon"]),
            resolution=ResolutionRule.from_dict(d["resolution"]),
            payload=payload_from_dict(d["payload"]),
            opens_on=None if opens is None else date.fromisoformat(opens),
        )


@dataclass(frozen=True)
class ResolutionRecord:
    """The outcome that settles one forecast, appended as its own record (never an edit).

    ``first_seen_at`` is the retrieval time of the raw snapshot the value came from and
    ``snapshot_sha256`` its hash, so anyone holding the raw store can check the value.
    """

    forecast_id: str
    resolved_at: datetime
    observation_date: date
    value: float
    source: str
    dataset: str
    first_seen_at: datetime
    snapshot_sha256: str

    def __post_init__(self) -> None:
        _need_text("forecast_id", self.forecast_id)
        need_utc("resolved_at", self.resolved_at)
        _need_date("observation_date", self.observation_date)
        _need_finite("value", self.value)
        _need_text("source", self.source)
        _need_text("dataset", self.dataset)
        need_utc("first_seen_at", self.first_seen_at)
        _need_sha256("snapshot_sha256", self.snapshot_sha256)
        if self.first_seen_at > self.resolved_at:
            raise InvalidForecastError("the snapshot was retrieved after the resolution time")

    def to_dict(self) -> JsonDict:
        return {
            "forecast_id": self.forecast_id,
            "resolved_at": utc_text(self.resolved_at),
            "observation_date": self.observation_date.isoformat(),
            "value": float(self.value),
            "source": self.source,
            "dataset": self.dataset,
            "first_seen_at": utc_text(self.first_seen_at),
            "snapshot_sha256": self.snapshot_sha256,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ResolutionRecord:
        return cls(
            forecast_id=d["forecast_id"],
            resolved_at=parse_utc(d["resolved_at"]),
            observation_date=date.fromisoformat(d["observation_date"]),
            value=d["value"],
            source=d["source"],
            dataset=d["dataset"],
            first_seen_at=parse_utc(d["first_seen_at"]),
            snapshot_sha256=d["snapshot_sha256"],
        )
