"""Step 12.3: raw-store adapter, weekly runner and the ``qrf ledger`` commands.

Synthetic only: a temporary raw store with FRED-shaped payloads, a temporary git repository,
and fake forecasters. No real forecast is logged.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from forecast_helpers import make_forecast

from quant_research.cli import main
from quant_research.data.collectors import fred
from quant_research.data.raw_store import RawStore
from quant_research.forecast import commands
from quant_research.forecast.errors import ResolutionError
from quant_research.forecast.ledger import Ledger
from quant_research.forecast.raw_source import RawStoreSource
from quant_research.forecast.records import (
    DistributionForecast,
    ForecastRecord,
    Horizon,
    ResolutionRule,
)
from quant_research.forecast.runner import log_forecasts, resolve_due

ORIGIN = date(2027, 1, 4)
Cap = pytest.CaptureFixture[str]


def payload(rows: dict[str, str]) -> bytes:
    return json.dumps({"observations": [{"date": d, "value": v} for d, v in rows.items()]}).encode()


def raw_store(tmp_path: Path) -> RawStore:
    """DEXUSEU snapshots: 4-5 Jan on 5 Jan, then 4-8 Jan with 5 Jan revised (6 Jan a holiday)."""
    store = RawStore(tmp_path / "raw")
    first = {"2027-01-04": "1.1000", "2027-01-05": "1.1100"}
    store.save("fred", "DEXUSEU", payload(first), url="u", ext="json",
               retrieved_at=datetime(2027, 1, 5, 21, tzinfo=UTC))  # fmt: skip
    store.save("fred", "DEXUSEU", payload(first), url="u", ext="json",
               retrieved_at=datetime(2027, 1, 6, 21, tzinfo=UTC))  # unchanged: ignored  # fmt: skip
    later = {"2027-01-04": "1.1000", "2027-01-05": "1.1150", "2027-01-06": ".",
             "2027-01-07": "1.1050", "2027-01-08": "1.1200"}  # fmt: skip
    store.save("fred", "DEXUSEU", payload(later), url="u", ext="json",
               retrieved_at=datetime(2027, 1, 9, 21, tzinfo=UTC))  # fmt: skip
    return store


def fx_forecast(fid: str, n: int, at: datetime, opens_on: date | None = None) -> ForecastRecord:
    rule = ResolutionRule("fred", "DEXUSEU", (ORIGIN,), ORIGIN + timedelta(days=1),
                          "sum_log_returns", next_count=n)  # fmt: skip
    return replace(make_forecast(fid, at=at, opens_on=opens_on), resolution=rule,
                   horizon=Horizon(n, "business_day"),
                   payload=DistributionForecast("normal", {"loc": 0.0, "scale": 0.01}))  # fmt: skip


AT = datetime(2027, 1, 4, 22, tzinfo=UTC)


# --------------------------------------------------------------------------- raw store adapter


def test_raw_source_keeps_every_stored_snapshot_with_its_hash(tmp_path: Path) -> None:
    store = raw_store(tmp_path)
    snaps = RawStoreSource(store, {"fred": fred.parse}).snapshots("fred", "DEXUSEU")
    assert len(snaps) == 2  # the unchanged event adds nothing
    stored = [e for e in store.events() if e.status == "stored"]
    assert [s.sha256 for s in snaps] == [e.sha256 for e in stored]
    assert date(2027, 1, 6) not in snaps[1].values  # FRED "." is a missing value


def test_raw_source_fails_loudly(tmp_path: Path) -> None:
    src = RawStoreSource(raw_store(tmp_path), {"fred": fred.parse})
    with pytest.raises(ResolutionError, match="no snapshot"):
        src.snapshots("fred", "DEXJPUS")
    with pytest.raises(ResolutionError, match="no parser"):
        src.snapshots("eia", "X")


# --------------------------------------------------------------------------- runner


class FakeForecaster:
    name = "fake"

    def __init__(self, records: list[ForecastRecord]) -> None:
        self.records = records
        self.failures: list[tuple[str, str]] = []

    def forecasts(self, created_at: datetime, source_commit: str) -> list[ForecastRecord]:
        return [
            replace(r, created_at=created_at, source_commit=source_commit) for r in self.records
        ]


def test_logging_is_idempotent_and_dry_run_writes_nothing(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "l.jsonl")
    fc = FakeForecaster([fx_forecast("a", 1, AT), fx_forecast("b", 3, AT)])
    assert len(log_forecasts(ledger, [fc], AT, "abc1234", dry_run=True)) == 2
    assert not ledger.path.exists()
    assert len(log_forecasts(ledger, [fc], AT, "abc1234")) == 2
    assert log_forecasts(ledger, [fc], AT + timedelta(hours=1), "abc1234") == []
    assert len(ledger.state().entries) == 2


def test_resolve_due_sorts_forecasts_into_the_right_buckets(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "l.jsonl")
    for rec in (
        fx_forecast("done", 3, AT),  # 4 Jan + next 3 published (5, 7, 8 Jan)
        fx_forecast("later", 9, AT + timedelta(seconds=1)),  # not enough days yet
        fx_forecast("sealed", 1, AT + timedelta(seconds=2), opens_on=date(2029, 1, 1)),
        fx_forecast("leaky", 1, datetime(2027, 1, 7, tzinfo=UTC)),  # logged after 5 Jan print
    ):
        ledger.append_forecast(rec)
    src = RawStoreSource(raw_store(tmp_path), {"fred": fred.parse})
    rep = resolve_due(ledger, src, datetime(2027, 1, 10, tzinfo=UTC))
    assert [r.forecast_id for r in rep.resolved] == ["done"]
    assert [fid for fid, _ in rep.pending] == ["later"]
    assert rep.sealed == ["sealed"]
    assert [fid for fid, _ in rep.failed] == ["leaky"]
    (r,) = rep.resolved
    # each input at its own first release: 5 Jan is 1.1100 (first print), not the revised 1.1150
    assert [i.value for i in r.inputs] == [1.1, 1.11, 1.105, 1.12]
    assert len({i.snapshot_sha256 for i in r.inputs}) == 2
    again = resolve_due(ledger, src, datetime(2027, 1, 11, tzinfo=UTC))
    assert again.resolved == [] and [f for f, _ in again.failed] == ["leaky"]


# --------------------------------------------------------------------------- commands


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()  # fmt: skip


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "ledger").mkdir(parents=True)
    (root / commands.LEDGER_FILE).write_text("")
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "user.name", "test")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "empty ledger")
    return root


def test_verify_against_a_ref_catches_rewritten_history(repo: Path, capsys: Cap) -> None:
    path = repo / commands.LEDGER_FILE
    ledger = Ledger(path)
    ledger.append_forecast(fx_forecast("a", 1, AT))
    git(repo, "commit", "-qam", "log a")
    ledger.append_forecast(fx_forecast("b", 1, AT + timedelta(minutes=1)))
    assert commands.verify(repo, path, "HEAD") == 0
    assert "only appended to since HEAD" in capsys.readouterr().out
    # rewrite: a different first entry with the same length
    path.write_text("")
    Ledger(path).append_forecast(fx_forecast("z", 1, AT))
    assert commands.verify(repo, path, "HEAD") == 1
    assert "changed" in capsys.readouterr().out
    assert commands.verify(repo, path, "no-such-ref") == 1


def test_log_refuses_a_dirty_tree_and_a_missing_tag(repo: Path, capsys: Cap) -> None:
    path = repo / commands.LEDGER_FILE
    fc = FakeForecaster([fx_forecast("a", 1, AT)])
    assert commands.log(repo, path, [fc], now=AT) == 1
    assert "not tagged" in capsys.readouterr().out
    git(repo, "tag", commands.PREREG_TAG)
    (repo / "x.txt").write_text("x")
    git(repo, "add", "x.txt")
    assert commands.log(repo, path, [fc], now=AT) == 1
    assert "uncommitted" in capsys.readouterr().out
    git(repo, "commit", "-qm", "x")
    assert commands.log(repo, path, [fc], now=AT) == 0
    (rec,) = Ledger(path).state().forecasts.values()
    assert rec.source_commit == git(repo, "rev-parse", "HEAD")


def test_cli_verify_and_dry_run(tmp_path: Path, capsys: Cap) -> None:
    path = tmp_path / "l.jsonl"
    Ledger(path).append_forecast(fx_forecast("a", 1, AT))
    assert main(["ledger", "verify", "--ledger", str(path)]) == 0
    assert "1 forecasts" in capsys.readouterr().out
    path.write_text(path.read_text().replace('"scale":0.01', '"scale":0.02'))
    assert main(["ledger", "verify", "--ledger", str(path)]) == 1


def test_one_origin_per_stream_per_week(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "l.jsonl")
    monday = datetime(2027, 1, 4, 22, tzinfo=UTC)
    log_forecasts(
        ledger, [FakeForecaster([fx_forecast("a-2027-01-04", 1, monday)])], monday, "abc1234"
    )
    # data refreshed mid-week: a new origin and id for the same stream, same ISO week
    thursday = monday + timedelta(days=3)
    later = FakeForecaster([replace(fx_forecast("a-2027-01-06", 1, thursday),
                                    data_through=date(2027, 1, 6))])  # fmt: skip
    assert log_forecasts(ledger, [later], thursday, "abc1234") == []
    assert len(log_forecasts(ledger, [later], monday + timedelta(days=7), "abc1234")) == 1


def test_logging_on_a_clean_layer_behind_the_raw_store_is_refused(tmp_path: Path) -> None:
    from quant_research.forecast.errors import LedgerError
    from quant_research.forecast.runner import latest_raw_date

    ledger = Ledger(tmp_path / "l.jsonl")
    src = RawStoreSource(raw_store(tmp_path), {"fred": fred.parse})  # raw runs to 8 Jan
    at = datetime(2027, 1, 9, 22, tzinfo=UTC)
    ok = replace(fx_forecast("ok", 1, at), data_through=date(2027, 1, 8))
    stale = replace(fx_forecast("stale", 2, at), data_through=date(2027, 1, 5))
    with pytest.raises(LedgerError, match="rebuild the clean layer"):
        log_forecasts(ledger, [FakeForecaster([ok, stale])], at, "abc1234",
                      latest_raw=latest_raw_date(src))  # fmt: skip
    assert not ledger.path.exists()  # nothing half-written
    assert len(log_forecasts(ledger, [FakeForecaster([ok])], at, "abc1234",
                             latest_raw=latest_raw_date(src))) == 1  # fmt: skip
