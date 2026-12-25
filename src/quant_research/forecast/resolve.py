"""Settle a forecast on the value first published for its observation date (ADR-0070).

Macro series such as CPI are revised after release. A target built from several observations
(a year-on-year change, a variance over h days) reads every input at its own first release,
each with its own snapshot hash (ADR-0073). A forecast is judged on what was first
published, because that is what the forecaster was trying to call, and a later revision must
never flip a score that was already counted. The raw store (ADR-0003) keeps every download as
an immutable, hashed snapshot, so "first published" is read as: the value in the earliest
snapshot, by retrieval time, that contains the observation date. That snapshot's hash goes in
the resolution record, so anyone with the raw store can check it.

Caveat: this is the first value the raw store saw. Downloads happen on the refresh schedule,
so the retrieval time is an upper bound on the release time, and a revision made between the
release and the next download would be missed. ALFRED vintages would close that gap; they are
left for later (ADR-0070).

The snapshot source is injected (``SnapshotSource``), so this module needs no warehouse and
the tests use small fakes. An adapter over ``RawStore`` comes with the logging command.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from quant_research.forecast.errors import (
    InvalidForecastError,
    PendingResolution,
    ResolutionError,
)
from quant_research.forecast.records import (
    ForecastRecord,
    ResolutionRecord,
    ResolvedInput,
    need_utc,
)
from quant_research.forecast.transforms import apply_transform


@dataclass(frozen=True)
class VintageSnapshot:
    """One raw download parsed into observation date -> value, with its hash and time."""

    sha256: str
    retrieved_at: datetime
    values: Mapping[date, float]

    def __post_init__(self) -> None:
        need_utc("retrieved_at", self.retrieved_at)


class SnapshotSource(Protocol):
    """Anything that can list the parsed snapshots of one raw dataset."""

    def snapshots(self, source: str, dataset: str) -> Sequence[VintageSnapshot]:
        """Every stored snapshot of ``source``/``dataset``, in any order."""
        ...


@dataclass(frozen=True)
class FirstPublished:
    """The first value seen for an observation date, and where it was seen."""

    value: float
    first_seen_at: datetime
    snapshot_sha256: str


def first_published(snapshots: Sequence[VintageSnapshot], observation_date: date) -> FirstPublished:
    """Value for ``observation_date`` in the earliest snapshot that has it.

    Raises ``ResolutionError`` if no snapshot has the date yet, and ``InvalidForecastError`` if
    the first value is not finite (a missing value must not settle a forecast). Two snapshots
    with the same retrieval time are ambiguous and also raise.
    """
    ordered = sorted(snapshots, key=lambda s: s.retrieved_at)
    times = [s.retrieved_at for s in ordered]
    if len(set(times)) != len(times):
        raise ResolutionError("two snapshots share a retrieval time; first release is ambiguous")
    for snap in ordered:
        if observation_date in snap.values:
            value = float(snap.values[observation_date])
            if not math.isfinite(value):
                raise InvalidForecastError(
                    f"first published value for {observation_date} is not finite"
                )
            return FirstPublished(value, snap.retrieved_at, snap.sha256)
    raise PendingResolution(f"no snapshot contains {observation_date.isoformat()} yet")


def next_dates(snapshots: Sequence[VintageSnapshot], origin: date, n: int) -> tuple[date, ...]:
    """The origin and the next ``n`` dates after it, as first seen in the raw store.

    Uses the earliest snapshot, by retrieval time, that holds the origin and at least ``n``
    later dates. Raises ``ResolutionError`` while no snapshot does yet (the forecast is still
    pending).
    """
    for snap in sorted(snapshots, key=lambda s: s.retrieved_at):
        if origin not in snap.values:
            continue
        later = sorted(d for d in snap.values if d > origin)
        if len(later) >= n:
            return (origin, *later[:n])
    raise PendingResolution(f"fewer than {n} observations after {origin.isoformat()} so far")


def resolve(
    record: ForecastRecord, source: SnapshotSource, resolved_at: datetime
) -> ResolutionRecord:
    """Build the resolution record for ``record`` from first-published inputs (ADR-0073).

    Each input date is read at its own first release, with its own snapshot hash, and the
    rule's transform turns the inputs into the outcome. With ``next_count`` the input dates
    are the origin plus the next n published dates (``next_dates``). The ledger checks the
    rest (sealed dates, ``resolve_after``, look-ahead) when the record is appended.

    Raises ``ResolutionError`` while an input is not published yet.
    """
    rule = record.resolution
    snaps = source.snapshots(rule.source, rule.dataset)
    if rule.next_count is None:
        dates = rule.observation_dates
    else:
        dates = next_dates(snaps, rule.observation_date, rule.next_count)
    inputs = []
    for d in dates:
        found = first_published(snaps, d)
        inputs.append(ResolvedInput(d, found.value, found.first_seen_at, found.snapshot_sha256))
    return ResolutionRecord(
        forecast_id=record.forecast_id,
        resolved_at=resolved_at,
        value=apply_transform(rule.transform, [i.value for i in inputs], dates),
        source=rule.source,
        dataset=rule.dataset,
        inputs=tuple(inputs),
    )
