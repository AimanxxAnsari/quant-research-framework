"""Resolution on first-published values (Pillar 12, step 12.1), with a fake snapshot store."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from forecast_helpers import make_forecast

from quant_research.forecast.errors import InvalidForecastError, ResolutionError
from quant_research.forecast.ledger import Ledger
from quant_research.forecast.resolve import VintageSnapshot, first_published, resolve

JAN = date(2027, 1, 1)


def snap(day: int, values: dict[date, float], tag: str) -> VintageSnapshot:
    return VintageSnapshot(tag * 64, datetime(2027, 2, day, 15, tzinfo=UTC), values)


class FakeStore:
    def __init__(self, snaps: Sequence[VintageSnapshot]) -> None:
        self.snaps = list(snaps)

    def snapshots(self, source: str, dataset: str) -> Sequence[VintageSnapshot]:
        assert (source, dataset) == ("fred", "CPIAUCSL")
        return self.snaps


# First release 3.1 on 11 Feb, revised to 2.9 on 11 Mar; listed out of order on purpose.
REVISED = [
    snap(25, {date(2026, 12, 1): 2.7, JAN: 2.9}, "c"),
    snap(1, {date(2026, 12, 1): 2.8}, "a"),
    snap(11, {date(2026, 12, 1): 2.7, JAN: 3.1}, "b"),
]


def test_first_published_ignores_later_revisions() -> None:
    found = first_published(REVISED, JAN)
    assert found.value == 3.1
    assert found.snapshot_sha256 == "b" * 64
    assert found.first_seen_at == datetime(2027, 2, 11, 15, tzinfo=UTC)


def test_missing_date_and_bad_values_fail_loudly() -> None:
    with pytest.raises(ResolutionError, match="no snapshot contains"):
        first_published(REVISED, date(2027, 2, 1))
    with pytest.raises(InvalidForecastError, match="not finite"):
        first_published([snap(11, {JAN: float("nan")}, "d")], JAN)
    with pytest.raises(ResolutionError, match="ambiguous"):
        first_published([snap(11, {JAN: 1.0}, "d"), snap(11, {JAN: 2.0}, "e")], JAN)
    with pytest.raises(InvalidForecastError):
        VintageSnapshot("f" * 64, datetime(2027, 2, 1), {})


def test_resolved_record_goes_into_the_ledger_with_its_snapshot_hash(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    f = make_forecast()
    ledger.append_forecast(f)
    r = resolve(f, FakeStore(REVISED), datetime(2027, 3, 30, tzinfo=UTC))
    ledger.append_resolution(r)
    (pair,) = ledger.resolved_pairs(date(2027, 3, 30))
    assert pair[1].value == 3.1 and pair[1].snapshot_sha256 == "b" * 64
    assert f.payload.event_happened(pair[1].value)  # type: ignore[union-attr]


def test_value_seen_before_the_forecast_is_refused(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    late = make_forecast(at=datetime(2027, 2, 12, tzinfo=UTC))  # logged after the release
    ledger.append_forecast(late)
    r = resolve(late, FakeStore(REVISED), datetime(2027, 3, 30, tzinfo=UTC))
    with pytest.raises(ResolutionError, match="already available"):
        ledger.append_resolution(r)
