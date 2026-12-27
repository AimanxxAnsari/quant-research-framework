"""What one forecast and one resolution look like (ADR-0071).

Every record is an immutable dataclass with a ``to_dict`` that gives plain JSON types and a
matching ``from_dict``. Validation happens in ``__post_init__``, so a bad record can never be
built, let alone logged.

Conventions:
- Times are timezone-aware UTC (``datetime`` with a zero offset), written as ISO 8601.
- Dates (``data_through``, observation dates, ``resolve_after``, ``opens_on``) are calendar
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
from quant_research.forecast.transforms import Transform, check_transform, dates_needed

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
    """How and when the outcome is read (ADR-0070, ADR-0073, ADR-0074).

    Rule ``first_published``: each input date is read at its own first release, the earliest
    raw-store snapshot of ``source``/``dataset`` that contains it, and the values are combined
    by ``transform`` (``transforms.py``).

    Two ways to name the input dates:
    - ``observation_dates`` alone: the exact dates, strictly increasing.
    - ``next_count`` = n with ``observation_dates`` = (origin,): the origin plus the next n
      dates the series publishes after it, whatever they turn out to be. Trading days are not
      known in advance (holidays, unscheduled closures), so an h-day return uses this form.

    Nobody may resolve before ``resolve_after``, which is on or after the last fixed date.
    """

    source: str
    dataset: str
    observation_dates: tuple[date, ...]
    resolve_after: date
    transform: Transform = "level"
    kind: Literal["first_published"] = "first_published"
    next_count: int | None = None

    def __post_init__(self) -> None:
        _need_text("source", self.source)
        _need_text("dataset", self.dataset)
        if not isinstance(self.observation_dates, tuple) or not self.observation_dates:
            raise InvalidForecastError("observation_dates must be a non-empty tuple of dates")
        for d in self.observation_dates:
            _need_date("observation date", d)
        _need_date("resolve_after", self.resolve_after)
        if self.kind != "first_published":
            raise InvalidForecastError(f"unknown resolution rule {self.kind!r}")
        check_transform(self.transform)
        n = self.next_count
        if n is not None:
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise InvalidForecastError(f"next_count must be a positive int, got {n!r}")
            if len(self.observation_dates) != 1:
                raise InvalidForecastError("with next_count, give only the origin date")
        if not dates_needed(self.transform, self.n_inputs):
            raise InvalidForecastError(f"{self.transform} cannot use {self.n_inputs} inputs")
        dates = self.observation_dates
        if any(b <= a for a, b in zip(dates, dates[1:], strict=False)):
            raise InvalidForecastError("observation dates must be strictly increasing")
        if self.resolve_after < self.observation_date:
            raise InvalidForecastError("resolve_after is before the last observation date")

    @property
    def n_inputs(self) -> int:
        """How many input values a resolution must carry."""
        n = self.next_count
        return len(self.observation_dates) + (0 if n is None else n)

    @property
    def observation_date(self) -> date:
        """The last fixed date (the origin when ``next_count`` is set)."""
        return self.observation_dates[-1]

    def to_dict(self) -> JsonDict:
        return {
            "kind": self.kind,
            "source": self.source,
            "dataset": self.dataset,
            "observation_dates": [d.isoformat() for d in self.observation_dates],
            "transform": self.transform,
            "resolve_after": self.resolve_after.isoformat(),
        } | ({} if self.next_count is None else {"next_count": self.next_count})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ResolutionRule:
        return cls(
            d["source"],
            d["dataset"],
            tuple(date.fromisoformat(x) for x in d["observation_dates"]),
            date.fromisoformat(d["resolve_after"]),
            d["transform"],
            d["kind"],
            d.get("next_count"),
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
class ResolvedInput:
    """One input value of a resolution, at its own first release.

    ``first_seen_at`` is the retrieval time of the raw snapshot the value came from and
    ``snapshot_sha256`` its hash, so anyone holding the raw store can check the value.
    """

    observation_date: date
    value: float
    first_seen_at: datetime
    snapshot_sha256: str

    def __post_init__(self) -> None:
        _need_date("observation_date", self.observation_date)
        _need_finite("value", self.value)
        need_utc("first_seen_at", self.first_seen_at)
        _need_sha256("snapshot_sha256", self.snapshot_sha256)

    def to_dict(self) -> JsonDict:
        return {
            "observation_date": self.observation_date.isoformat(),
            "value": float(self.value),
            "first_seen_at": utc_text(self.first_seen_at),
            "snapshot_sha256": self.snapshot_sha256,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ResolvedInput:
        return cls(
            date.fromisoformat(d["observation_date"]),
            d["value"],
            parse_utc(d["first_seen_at"]),
            d["snapshot_sha256"],
        )


@dataclass(frozen=True)
class ResolutionRecord:
    """The outcome that settles one forecast, appended as its own record (never an edit).

    ``inputs`` are the raw values in date order, each with its own snapshot hash; ``value`` is
    the transformed outcome. The ledger recomputes ``value`` from ``inputs`` on every read.
    """

    forecast_id: str
    resolved_at: datetime
    value: float
    source: str
    dataset: str
    inputs: tuple[ResolvedInput, ...]

    def __post_init__(self) -> None:
        _need_text("forecast_id", self.forecast_id)
        need_utc("resolved_at", self.resolved_at)
        _need_finite("value", self.value)
        _need_text("source", self.source)
        _need_text("dataset", self.dataset)
        if not isinstance(self.inputs, tuple) or not self.inputs:
            raise InvalidForecastError("a resolution needs at least one input value")
        dates = [i.observation_date for i in self.inputs]
        if any(b <= a for a, b in zip(dates, dates[1:], strict=False)):
            raise InvalidForecastError(
                "resolution inputs must be in strictly increasing date order"
            )
        if any(i.first_seen_at > self.resolved_at for i in self.inputs):
            raise InvalidForecastError("a snapshot was retrieved after the resolution time")

    @property
    def observation_dates(self) -> tuple[date, ...]:
        return tuple(i.observation_date for i in self.inputs)

    @property
    def first_seen_at(self) -> datetime:
        """When the outcome became fully known: the latest first-seen time of any input."""
        return max(i.first_seen_at for i in self.inputs)

    def to_dict(self) -> JsonDict:
        return {
            "forecast_id": self.forecast_id,
            "resolved_at": utc_text(self.resolved_at),
            "value": float(self.value),
            "source": self.source,
            "dataset": self.dataset,
            "inputs": [i.to_dict() for i in self.inputs],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ResolutionRecord:
        return cls(
            forecast_id=d["forecast_id"],
            resolved_at=parse_utc(d["resolved_at"]),
            value=d["value"],
            source=d["source"],
            dataset=d["dataset"],
            inputs=tuple(ResolvedInput.from_dict(x) for x in d["inputs"]),
        )
