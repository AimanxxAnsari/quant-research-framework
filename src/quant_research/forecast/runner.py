"""The weekly ledger run: log new forecasts, settle the ones that are due.

    log_forecasts(ledger, forecasters, created_at, commit)  -> records appended
    resolve_due(ledger, source, now)                        -> what was settled, and why not

Both are idempotent: a forecast id already in the ledger is skipped, and a forecast already
resolved is left alone, so running twice in a week adds nothing new. Forecasters are injected
(``Forecaster`` protocol), so the run can be tested without the warehouse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from quant_research.errors import QuantResearchError
from quant_research.forecast.errors import PendingResolution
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


def log_forecasts(
    ledger: Ledger,
    forecasters: Sequence[Forecaster],
    created_at: datetime,
    source_commit: str,
    dry_run: bool = False,
) -> list[ForecastRecord]:
    """Append every new forecast (ids already logged are skipped); return the new ones."""
    known = set(ledger.state().forecasts)
    new: list[ForecastRecord] = []
    for f in forecasters:
        for rec in f.forecasts(created_at, source_commit):
            if rec.forecast_id in known:
                continue
            if not dry_run:
                ledger.append_forecast(rec)
            known.add(rec.forecast_id)
            new.append(rec)
    return new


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
