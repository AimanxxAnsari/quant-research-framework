"""Resolution on first-published values (Pillar 12), with a fake snapshot store.

Covers single values and targets built from several observations (ADR-0073): each input at
its own first release with its own snapshot hash, then a transform.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from forecast_helpers import T0, make_forecast, make_resolution

from quant_research.forecast.errors import (
    InvalidForecastError,
    LedgerIntegrityError,
    ResolutionError,
)
from quant_research.forecast.ledger import Ledger
from quant_research.forecast.records import (
    DistributionForecast,
    Horizon,
    ResolutionRule,
    Target,
)
from quant_research.forecast.resolve import VintageSnapshot, first_published, resolve
from quant_research.forecast.transforms import apply_transform

JAN26, JAN27 = date(2026, 1, 1), date(2027, 1, 1)


def snap(
    month: int, day: int, values: dict[date, float], tag: str, year: int = 2027
) -> VintageSnapshot:
    return VintageSnapshot(tag * 64, datetime(year, month, day, 15, tzinfo=UTC), values)


class FakeStore:
    def __init__(self, snaps: Sequence[VintageSnapshot]) -> None:
        self.snaps = list(snaps)

    def snapshots(self, source: str, dataset: str) -> Sequence[VintageSnapshot]:
        return self.snaps


# Jan 2026 first printed 300.0 (Feb 2026), revised to 301.0 later. Jan 2027 first printed 309.3
# (11 Feb 2027), revised to 309.0 on 11 Mar. Listed out of order on purpose.
CPI = [
    snap(3, 11, {JAN26: 301.0, JAN27: 309.0}, "c"),
    snap(2, 11, {JAN26: 300.0}, "a", year=2026),
    snap(2, 11, {JAN26: 301.0, JAN27: 309.3}, "b"),
]


# --------------------------------------------------------------------------- transforms


def test_transforms_known_answers() -> None:
    assert apply_transform("level", [2.5]) == 2.5
    assert apply_transform("difference", [4.1, 3.9]) == pytest.approx(-0.2)
    assert apply_transform("pct_change", [300.0, 309.0]) == pytest.approx(3.0)
    prices = [100.0, 101.0, 99.0, 99.0]
    expected = math.log(1.01) ** 2 + math.log(99 / 101) ** 2 + 0.0
    assert apply_transform("sum_sq_log_returns", prices) == pytest.approx(expected, rel=1e-14)
    # a constant price has zero realised variance; a doubling has (ln 2)^2
    assert apply_transform("sum_sq_log_returns", [5.0, 5.0, 5.0]) == 0.0
    assert apply_transform("sum_sq_log_returns", [1.0, 2.0]) == pytest.approx(math.log(2) ** 2)


@pytest.mark.parametrize(
    ("transform", "values"),
    [
        ("level", [1.0, 2.0]),
        ("pct_change", [1.0]),
        ("pct_change", [0.0, 1.0]),
        ("sum_sq_log_returns", [1.0]),
        ("sum_sq_log_returns", [1.0, -1.0]),
        ("difference", [1.0, float("nan")]),
        ("log_change", [1.0, 2.0]),
    ],
)
def test_bad_transform_inputs_raise(transform: str, values: list[float]) -> None:
    with pytest.raises(InvalidForecastError):
        apply_transform(transform, values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "build",
    [
        lambda: ResolutionRule("fred", "X", (JAN27,), JAN27, "pct_change"),
        lambda: ResolutionRule("fred", "X", (JAN27, JAN26), JAN27, "pct_change"),
        lambda: ResolutionRule("fred", "X", (JAN26, JAN26), JAN27, "difference"),
        lambda: ResolutionRule("fred", "X", (JAN26, JAN27), JAN26, "difference"),
        lambda: ResolutionRule("fred", "X", (), JAN27),
        lambda: ResolutionRule("fred", "X", [JAN27], JAN27),  # type: ignore[arg-type]
    ],
)
def test_bad_rules_cannot_be_built(build: object) -> None:
    with pytest.raises(InvalidForecastError):
        build()  # type: ignore[operator]


# --------------------------------------------------------------------------- first release


def test_first_published_ignores_later_revisions() -> None:
    found = first_published(CPI, JAN27)
    assert found.value == 309.3 and found.snapshot_sha256 == "b" * 64
    assert found.first_seen_at == datetime(2027, 2, 11, 15, tzinfo=UTC)


def test_missing_date_and_bad_values_fail_loudly() -> None:
    with pytest.raises(ResolutionError, match="no snapshot contains"):
        first_published(CPI, date(2027, 2, 1))
    with pytest.raises(InvalidForecastError, match="not finite"):
        first_published([snap(2, 11, {JAN27: float("nan")}, "d")], JAN27)
    with pytest.raises(ResolutionError, match="ambiguous"):
        first_published([snap(2, 11, {JAN27: 1.0}, "d"), snap(2, 11, {JAN27: 2.0}, "e")], JAN27)
    with pytest.raises(InvalidForecastError):
        VintageSnapshot("f" * 64, datetime(2027, 2, 1), {})


def test_year_on_year_reads_each_input_at_its_own_first_release(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    f = make_forecast()
    ledger.append_forecast(f)
    r = resolve(f, FakeStore(CPI), datetime(2027, 3, 30, tzinfo=UTC))
    # base 300.0 from its 2026 print (not the revised 301.0), new month 309.3 from its first print
    assert [i.value for i in r.inputs] == [300.0, 309.3]
    assert [i.snapshot_sha256 for i in r.inputs] == ["a" * 64, "b" * 64]
    assert r.value == pytest.approx(3.1)
    ledger.append_resolution(r)
    (pair,) = ledger.resolved_pairs(date(2027, 3, 30))
    assert pair[1] == r
    assert f.payload.event_happened(pair[1].value)  # type: ignore[union-attr]


def test_variance_target_from_daily_prices(tmp_path: Path) -> None:
    days = [date(2027, 1, d) for d in (4, 5, 6, 7)]  # origin price plus h = 3 days
    prices = {days[0]: 1.10, days[1]: 1.111, days[2]: 1.0999, days[3]: 1.1044}
    daily = [snap(1, d.day, {x: prices[x] for x in days if x <= d}, str(i))
             for i, d in enumerate(days)]  # fmt: skip
    rule = ResolutionRule("fred", "DEXUSEU", tuple(days), days[-1], "sum_sq_log_returns")
    f = replace(make_forecast(at=datetime(2027, 1, 4, 16, tzinfo=UTC)),
                target=Target("EURUSD_VAR3", "sum of squared daily log returns, 3 days",
                              "decimal"),
                horizon=Horizon(3, "business_day"), resolution=rule,
                payload=DistributionForecast("normal", {"loc": 1e-4, "scale": 5e-5}))  # fmt: skip
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append_forecast(f)
    r = resolve(f, FakeStore(daily), datetime(2027, 1, 8, tzinfo=UTC))
    logs = [math.log(prices[d]) for d in days]
    expected = sum((b - a) ** 2 for a, b in zip(logs, logs[1:], strict=False))
    assert r.value == pytest.approx(expected, rel=1e-14)
    assert r.first_seen_at == datetime(2027, 1, 7, 15, tzinfo=UTC)  # the last price
    ledger.append_resolution(r)  # the origin price was known at logging time; that is fine


def test_outcome_known_when_logged_is_refused(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    late = make_forecast(at=datetime(2027, 2, 12, tzinfo=UTC))  # logged after the release
    ledger.append_forecast(late)
    r = resolve(late, FakeStore(CPI), datetime(2027, 3, 30, tzinfo=UTC))
    with pytest.raises(ResolutionError, match="already available"):
        ledger.append_resolution(r)


def test_value_that_does_not_match_its_inputs_is_refused(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append_forecast(make_forecast())
    honest = make_resolution()
    with pytest.raises(ResolutionError, match="pct_change of its inputs"):
        ledger.append_resolution(replace(honest, value=honest.value + 0.5))
    with pytest.raises(ResolutionError, match="rule says"):
        ledger.append_resolution(replace(honest, inputs=honest.inputs[1:]))
    ledger.append_resolution(honest)


def test_rebuilt_chain_with_a_wrong_outcome_fails_verification(tmp_path: Path) -> None:
    from quant_research.forecast.chain import GENESIS, Entry

    ledger = Ledger(tmp_path / "ledger.jsonl")
    f, r = make_forecast(), make_resolution()
    body = dict(r.to_dict(), value=r.value + 1.0)
    e0 = Entry.make(0, GENESIS, "forecast", f.to_dict())
    e1 = Entry.make(1, e0.hash, "resolution", body)
    ledger.path.write_text(e0.to_line() + "\n" + e1.to_line() + "\n")
    with pytest.raises(LedgerIntegrityError, match="inputs gives"):
        ledger.state()


def test_single_value_rule_still_works(tmp_path: Path) -> None:
    rule = ResolutionRule("fred", "UNRATE", (JAN27,), date(2027, 2, 10))
    f = replace(make_forecast(), resolution=rule)
    store = FakeStore([snap(2, 6, {JAN27: 4.2}, "e")])
    r = resolve(f, store, T0 + timedelta(days=40))
    assert r.value == 4.2 and r.observation_dates == (JAN27,)
