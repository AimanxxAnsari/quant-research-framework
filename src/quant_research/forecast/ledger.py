"""Append-only forecast ledger on a hash-chained JSONL file (ADR-0070, ADR-0071).

    ledger = Ledger(path)
    ledger.append_forecast(record)          # log a forecast when it is made
    ledger.append_resolution(resolution)    # settle it later, as a new record
    ledger.resolved_pairs(today)            # (forecast, resolution) pairs open for scoring

Every write first verifies the whole file, so nothing is ever added to a broken chain, and
only appends: there is no update or delete. Rules checked on the way in:

- forecast ids are unique; each id is resolved at most once, and only after it was logged;
- times never go backwards from one entry to the next;
- a resolution must match its forecast's rule (source, dataset, observation date) and comes no
  earlier than ``resolve_after``;
- a sealed forecast (``opens_on`` set) is never resolved or scored before ``opens_on``;
- the outcome must equal the rule's transform of its inputs (recomputed on every read);
- the outcome must not have been fully known when the forecast was made: the latest input
  was first seen after ``created_at``, or it was no forecast.

The clock is always passed in (``resolved_at``, ``today``); nothing here reads the system time.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from quant_research.forecast.chain import (
    GENESIS,
    Entry,
    Kind,
    split_lines,
    verify_lines,
)
from quant_research.forecast.errors import (
    DuplicateForecastError,
    InvalidForecastError,
    LedgerIntegrityError,
    ResolutionError,
    SealedForecastError,
)
from quant_research.forecast.records import (
    ForecastRecord,
    JsonDict,
    ResolutionRecord,
    ResolutionRule,
)
from quant_research.forecast.transforms import apply_transform


def is_open(record: ForecastRecord, today: date) -> bool:
    """False while a sealed forecast is before its opening date; True otherwise."""
    return record.opens_on is None or today >= record.opens_on


def ensure_open(record: ForecastRecord, today: date) -> None:
    """Raise ``SealedForecastError`` if ``record`` is sealed and ``today`` is before it opens.

    The single guard used by resolution, by replaying the file and by scoring, so a holdout
    signal cannot leak through one path while another blocks it.
    """
    if record.opens_on is not None and not is_open(record, today):
        raise SealedForecastError(
            f"forecast {record.forecast_id!r} is sealed until {record.opens_on.isoformat()}; "
            f"it cannot be resolved or scored on {today.isoformat()}"
        )


@dataclass(frozen=True)
class LedgerState:
    """A verified snapshot of the ledger: forecasts and resolutions keyed by forecast id."""

    entries: tuple[Entry, ...]
    forecasts: dict[str, ForecastRecord]
    resolutions: dict[str, ResolutionRecord]

    @property
    def head(self) -> str:
        """Hash of the last entry (64 zeros for an empty ledger)."""
        return self.entries[-1].hash if self.entries else GENESIS


def _record(e: Entry) -> ForecastRecord | ResolutionRecord:
    """Rebuild the record held by an entry; a body that does not parse is an integrity error."""
    try:
        if e.kind == "forecast":
            return ForecastRecord.from_dict(e.body)
        return ResolutionRecord.from_dict(e.body)
    except (KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError(f"entry {e.seq}: record does not parse ({exc})") from exc


def _check_rules(entries: tuple[Entry, ...]) -> LedgerState:
    """Replay the entries and enforce the ledger rules; the chain itself is already checked."""
    forecasts: dict[str, ForecastRecord] = {}
    resolutions: dict[str, ResolutionRecord] = {}
    last: datetime | None = None
    for e in entries:
        rec = _record(e)
        t = rec.created_at if isinstance(rec, ForecastRecord) else rec.resolved_at
        if last is not None and t < last:
            raise LedgerIntegrityError(f"entry {e.seq}: time goes backwards ({t.isoformat()})")
        last = t
        if isinstance(rec, ForecastRecord):
            f = rec
            if f.forecast_id in forecasts:
                raise LedgerIntegrityError(f"entry {e.seq}: duplicate id {f.forecast_id!r}")
            forecasts[f.forecast_id] = f
        else:
            r = rec
            target = forecasts.get(r.forecast_id)
            if target is None or r.forecast_id in resolutions:
                raise LedgerIntegrityError(f"entry {e.seq}: bad resolution of {r.forecast_id!r}")
            try:  # a chain rebuilt by hand must still keep the resolution rules
                ensure_open(target, r.resolved_at.date())
                _check_resolution(target, r)
            except (SealedForecastError, ResolutionError, InvalidForecastError) as exc:
                raise LedgerIntegrityError(f"entry {e.seq}: {exc}") from exc
            resolutions[r.forecast_id] = r
    return LedgerState(entries, forecasts, resolutions)


def _dates_match(rule: ResolutionRule, got: tuple[date, ...]) -> bool:
    if rule.next_count is None:
        return got == rule.observation_dates
    return len(got) == rule.n_inputs and got[0] == rule.observation_date


def _check_resolution(f: ForecastRecord, r: ResolutionRecord) -> None:
    rule = f.resolution
    if (r.source, r.dataset) != (rule.source, rule.dataset) or not _dates_match(
        rule, r.observation_dates
    ):
        wanted = [d.isoformat() for d in rule.observation_dates]
        if rule.next_count is not None:
            wanted.append(f"+ next {rule.next_count}")
        raise ResolutionError(
            f"resolution of {f.forecast_id!r} reads {r.source}/{r.dataset} on "
            f"{[d.isoformat() for d in r.observation_dates]}, but the rule says "
            f"{rule.source}/{rule.dataset} on {wanted}"
        )
    expected = apply_transform(rule.transform, [i.value for i in r.inputs], r.observation_dates)
    # Recomputed with the same code, so only last-digit libm differences are tolerated.
    if not math.isclose(r.value, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ResolutionError(
            f"resolution of {f.forecast_id!r} says {r.value!r}, but {rule.transform} of its "
            f"inputs gives {expected!r}"
        )
    if r.resolved_at.date() < rule.resolve_after:
        raise ResolutionError(
            f"{f.forecast_id!r} cannot be resolved before {rule.resolve_after.isoformat()}"
        )
    if r.first_seen_at <= f.created_at:
        raise ResolutionError(
            f"the outcome of {f.forecast_id!r} was already available when it was logged"
        )


class Ledger:
    """A ledger file. Reading verifies it; writing appends one canonical line and syncs."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def state(self, expected_head: str | None = None) -> LedgerState:
        """Verify the file (chain and rules) and return what it holds.

        ``expected_head``: the head hash recorded elsewhere (a pushed commit or tag), which
        also catches entries cut off the end.
        """
        text = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
        return _check_rules(verify_lines(split_lines(text), expected_head))

    def _append(self, state: LedgerState, kind: Kind, body: JsonDict) -> Entry:
        entry = Entry.make(len(state.entries), state.head, kind, body)
        _check_rules((*state.entries, entry))  # the new line must keep every rule
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(entry.to_line() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return entry

    def append_forecast(self, record: ForecastRecord) -> Entry:
        """Log a new forecast. Raises ``DuplicateForecastError`` if its id is already used."""
        state = self.state()
        if record.forecast_id in state.forecasts:
            raise DuplicateForecastError(f"forecast id {record.forecast_id!r} is already logged")
        return self._append(state, "forecast", record.to_dict())

    def append_resolution(self, record: ResolutionRecord) -> Entry:
        """Settle a logged forecast. Sealed forecasts are refused before their opening date."""
        state = self.state()
        f = state.forecasts.get(record.forecast_id)
        if f is None:
            raise ResolutionError(f"no forecast with id {record.forecast_id!r}")
        if record.forecast_id in state.resolutions:
            raise ResolutionError(f"forecast {record.forecast_id!r} is already resolved")
        ensure_open(f, record.resolved_at.date())
        _check_resolution(f, record)
        return self._append(state, "resolution", record.to_dict())

    def resolved_pairs(self, today: date) -> list[tuple[ForecastRecord, ResolutionRecord]]:
        """Resolved forecasts that may be scored on ``today``, in logging order.

        Sealed forecasts still before their opening date are left out. They cannot have been
        resolved yet anyway; the filter is there so scoring never depends on that alone.
        """
        state = self.state()
        return [
            (f, state.resolutions[fid])
            for fid, f in state.forecasts.items()
            if fid in state.resolutions and is_open(f, today)
        ]
