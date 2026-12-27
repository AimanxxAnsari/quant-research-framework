"""``qrf ledger verify | log | resolve``: the forecast ledger from the command line.

    qrf ledger verify [--against REF]   replay the chain and rules; with REF (for example
                                        origin/main) also check the file only grew since REF
    qrf ledger log [--dry-run]          log this week's registered forecasts
    qrf ledger resolve [--dry-run]      settle every forecast that is due, from the raw store

The ledger lives at ``ledger/forecasts.jsonl`` in the repository. Logging writes only when
the tree is clean (so ``source_commit`` names the code that ran) and the Pillar 12
pre-registration is tagged; ``--dry-run`` shows what would be logged without either check
and without writing. These functions print for the user and return an exit code.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

from quant_research.forecast.chain import assert_append_only
from quant_research.forecast.errors import LedgerError, ResolutionError
from quant_research.forecast.ledger import Ledger
from quant_research.forecast.resolve import SnapshotSource
from quant_research.forecast.runner import (
    Forecaster,
    latest_raw_date,
    log_forecasts,
    resolve_due,
)

LEDGER_FILE = Path("ledger") / "forecasts.jsonl"
PREREG_TAG = "pillar12-preregistration"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


def ledger_at_ref(root: Path, ref: str, rel: Path = LEDGER_FILE) -> str:
    """The ledger file's text at a git ref; empty if the file did not exist there yet."""
    if _git(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
        raise LedgerError(f"unknown git ref {ref!r}")
    shown = _git(root, "show", f"{ref}:{rel.as_posix()}")
    return shown.stdout if shown.returncode == 0 else ""


def verify(root: Path, path: Path, against: str | None = None) -> int:
    """Print what the ledger holds; 1 if it does not verify or was not only appended to."""
    try:
        state = Ledger(path).state()
        if against is not None:
            text = path.read_text(encoding="utf-8") if path.exists() else ""
            assert_append_only(ledger_at_ref(root, against), text)
    except LedgerError as exc:
        print(f"ledger FAILED: {exc}")
        return 1
    extra = f"; only appended to since {against}" if against else ""
    print(f"ledger OK: {len(state.entries)} entries, {len(state.forecasts)} forecasts, "
          f"{len(state.resolutions)} resolved, head {state.head[:12]}{extra}")  # fmt: skip
    return 0


def _commit_or_refuse(root: Path) -> str:
    if _git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise LedgerError("the working tree has uncommitted changes; commit before logging")
    if not _git(root, "tag", "-l", PREREG_TAG).stdout.strip():
        raise LedgerError(f"the Pillar 12 pre-registration is not tagged ({PREREG_TAG})")
    return _git(root, "rev-parse", "HEAD").stdout.strip()


def log(root: Path, path: Path, forecasters: list[Forecaster], dry_run: bool = False,
        now: datetime | None = None, source: SnapshotSource | None = None) -> int:  # fmt: skip
    """Log new forecasts. Returns 1 if a guard refuses or a forecaster skipped a series."""
    try:
        commit = _git(root, "rev-parse", "HEAD").stdout.strip() if dry_run else (
            _commit_or_refuse(root))  # fmt: skip
        stale = latest_raw_date(source) if source is not None else None
        new = log_forecasts(Ledger(path), forecasters, now or datetime.now(UTC), commit,
                            dry_run, stale)  # fmt: skip
    except (LedgerError, ResolutionError) as exc:
        print(f"ledger log refused: {exc}")
        return 1
    verb = "would log" if dry_run else "logged"
    print(f"{verb} {len(new)} new forecasts")
    for rec in new[:5]:
        print(f"  {rec.forecast_id}")
    skipped = [x for f in forecasters for x in getattr(f, "failures", [])]
    for label, why in skipped:
        print(f"  SKIPPED {label}: {why}")
    return 1 if skipped else 0


def resolve(path: Path, source: SnapshotSource, dry_run: bool = False,
            now: datetime | None = None) -> int:  # fmt: skip
    """Settle due forecasts. Returns 1 if any failed (pending ones are not failures)."""
    try:
        rep = resolve_due(Ledger(path), source, now or datetime.now(UTC), dry_run)
    except LedgerError as exc:
        print(f"ledger resolve refused: {exc}")
        return 1
    verb = "would resolve" if dry_run else "resolved"
    print(f"{verb} {len(rep.resolved)}, pending {len(rep.pending)}, "
          f"sealed {len(rep.sealed)}, failed {len(rep.failed)}")  # fmt: skip
    for fid, why in rep.failed:
        print(f"  FAILED {fid}: {why}")
    return 1 if rep.failed else 0
