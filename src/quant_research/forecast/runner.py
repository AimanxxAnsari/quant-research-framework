"""The weekly ledger run: log new forecasts, settle the ones that are due.

    log_forecasts(ledger, forecasters, created_at, commit)  -> records appended
    resolve_due(ledger, source, now)                        -> what was settled, and why not

Both are idempotent: a stream (model, series, horizon) that already has a forecast this ISO week
is skipped, and a forecast already resolved is left alone, so running twice in a week adds
nothing new. Forecasters are injected
(``Forecaster`` protocol), so the run can be tested without the warehouse.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Protocol

from quant_research.errors import QuantResearchError
from quant_research.forecast.errors import LedgerError, PendingResolution
from quant_research.forecast.ledger import Ledger, is_open
from quant_research.forecast.records import ForecastRecord, ResolutionRecord
from quant_research.forecast.resolve import SnapshotSource, resolve


class Forecaster(Protocol):
    """Something that makes this week's forecasts."""

    @property
    def name(self) -> str:
        """Short label for messages."""
        ...

    def forecasts(self, created_at: datetime, source_commit: str) -> list[ForecastRecord]:
        """The forecasts to log now, stamped with the given time and commit."""
        ...


def stream_key(rec: ForecastRecord) -> tuple[str, str, int, str]:
    """What makes two forecasts the same weekly stream: model, target series and horizon."""
    return (rec.source_model, rec.target.series_id, rec.horizon.length, rec.horizon.unit)


def _week(t: datetime) -> tuple[int, int]:
    iso = t.isocalendar()
    return (iso.year, iso.week)


def log_forecasts(
    ledger: Ledger,
    forecasters: Sequence[Forecaster],
    created_at: datetime,
    source_commit: str,
    dry_run: bool = False,
    latest_raw: Callable[[ForecastRecord], date | None] | None = None,
) -> list[ForecastRecord]:
    """Append every new forecast and return the new ones.

    Skipped: an id already logged, and a stream (``stream_key``) that already has a forecast
    created in the same ISO week, so each stream gets at most one origin per week even if the
    data is refreshed between two runs. If ``latest_raw`` is given and the raw store already
    holds a date after a record's ``data_through``, the forecast would be made on stale data
    and its first target value would already be public, so the run is refused.
    """
    state = ledger.state()
    known = set(state.forecasts)
    week = _week(created_at)
    done = {stream_key(r) for r in state.forecasts.values() if _week(r.created_at) == week}
    new: list[ForecastRecord] = []
    for f in forecasters:
        for rec in f.forecasts(created_at, source_commit):
            if rec.forecast_id in known or stream_key(rec) in done:
                continue
            last = latest_raw(rec) if latest_raw is not None else None
            if last is not None and last > rec.data_through:
                raise LedgerError(
                    f"{rec.forecast_id}: the raw store has data to {last}, after the forecast's "
                    f"data_through {rec.data_through}; rebuild the clean layer before logging"
                )
            new.append(rec)
            known.add(rec.forecast_id)
            done.add(stream_key(rec))
    if not dry_run:
        for rec in new:  # only after every record passed the checks
            ledger.append_forecast(rec)
    return new


def latest_raw_date(source: SnapshotSource) -> Callable[[ForecastRecord], date | None]:
    """Last observation date in the newest raw snapshot of a record's resolution dataset."""

    def last(rec: ForecastRecord) -> date | None:
        rule = rec.resolution
        snaps = source.snapshots(rule.source, rule.dataset)
        return max(snaps[-1].values) if snaps and snaps[-1].values else None

    return last


@dataclass
class ResolveReport:
    """Outcome of one resolve pass, for the command line to print."""

    resolved: list[ResolutionRecord] = field(default_factory=list)
    pending: list[tuple[str, str]] = field(default_factory=list)
    sealed: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def resolve_due(
    ledger: Ledger, source: SnapshotSource, now: datetime, dry_run: bool = False
) -> ResolveReport:
    """Try to settle every unresolved forecast whose ``resolve_after`` has passed.

    Sealed forecasts before their opening date are listed, never touched. A forecast whose
    inputs are not published yet is pending. Anything else that goes wrong (a look-ahead, a
    bad value) is reported as failed rather than stopping the run, so one broken series does
    not block the rest; the command line exits non-zero when any failed.
    """
    report = ResolveReport()
    state = ledger.state()
    today = now.date()
    for fid, f in state.forecasts.items():
        if fid in state.resolutions:
            continue
        if not is_open(f, today):
            report.sealed.append(fid)
            continue
        if today < f.resolution.resolve_after:
            report.pending.append((fid, f"not before {f.resolution.resolve_after.isoformat()}"))
            continue
        try:
            rec = resolve(f, source, now)
            if not dry_run:
                ledger.append_resolution(rec)
            report.resolved.append(rec)
        except PendingResolution as exc:
            report.pending.append((fid, str(exc)))
        except (QuantResearchError, ValueError) as exc:
            report.failed.append((fid, str(exc)))
    return report
