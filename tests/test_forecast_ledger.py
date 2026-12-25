"""Forecast ledger (Pillar 12, step 12.1): hashing, tamper detection, append-only rules.

Everything runs on synthetic records in a temporary folder; no real forecast is logged.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from forecast_helpers import T0, make_forecast, make_resolution
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_research.errors import DataIntegrityError, QuantResearchError
from quant_research.forecast.chain import (
    GENESIS,
    Entry,
    assert_append_only,
    canonical,
    entry_hash,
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
from quant_research.forecast.ledger import Ledger, ensure_open
from quant_research.forecast.records import (
    DistributionForecast,
    ForecastRecord,
    Horizon,
    ProbabilityForecast,
    QuantileForecast,
    ResolutionRecord,
)


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "ledger.jsonl")


def filled(ledger: Ledger) -> Ledger:
    ledger.append_forecast(make_forecast("f1"))
    ledger.append_forecast(make_forecast("f2", at=T0 + timedelta(minutes=1)))
    ledger.append_resolution(make_resolution("f1"))
    return ledger


# --------------------------------------------------------------------------- hashing


def test_hash_is_pinned_to_a_known_value() -> None:
    # A golden value: if this changes, every existing ledger would stop verifying.
    body = make_forecast().to_dict()
    assert entry_hash(0, GENESIS, "forecast", body) == GOLDEN_HASH


def test_hash_ignores_key_order_but_not_values() -> None:
    body = make_forecast().to_dict()
    shuffled = dict(reversed(list(body.items())))
    assert entry_hash(0, GENESIS, "forecast", shuffled) == entry_hash(0, GENESIS, "forecast", body)
    changed = make_forecast(payload=ProbabilityForecast(">=", 3.0, 0.41)).to_dict()
    assert entry_hash(0, GENESIS, "forecast", changed) != entry_hash(0, GENESIS, "forecast", body)


def test_canonical_json_refuses_nan() -> None:
    with pytest.raises(ValueError):
        canonical({"x": float("nan")})


def test_records_round_trip_through_json() -> None:
    for payload in (
        ProbabilityForecast("<", -1.5, 0.0),
        QuantileForecast((0.05, 0.5, 0.95), (-2.0, 0.0, 2.0)),
        DistributionForecast("student_t", {"loc": 0.0, "scale": 1.2, "df": 5.0}),
    ):
        f = make_forecast(payload=payload, opens_on=date(2029, 1, 1))
        assert ForecastRecord.from_dict(json.loads(json.dumps(f.to_dict()))) == f
    r = make_resolution()
    assert ResolutionRecord.from_dict(json.loads(json.dumps(r.to_dict()))) == r


# --------------------------------------------------------------------------- tampering


def test_untouched_ledger_verifies_and_reports_its_head(ledger: Ledger) -> None:
    state = filled(ledger).state()
    assert len(state.entries) == 3
    assert set(state.forecasts) == {"f1", "f2"} and set(state.resolutions) == {"f1"}
    assert ledger.state(expected_head=state.head).head == state.head


def _lines(ledger: Ledger) -> list[str]:
    return split_lines(ledger.path.read_text())


def _write(ledger: Ledger, lines: list[str]) -> None:
    ledger.path.write_text("".join(x + "\n" for x in lines))


def test_editing_a_value_is_detected(ledger: Ledger) -> None:
    lines = _lines(filled(ledger))
    _write(ledger, [lines[0].replace('"probability":0.4', '"probability":0.9'), *lines[1:]])
    with pytest.raises(LedgerIntegrityError, match="line 1: hash"):
        ledger.state()


def test_rehashing_an_edited_line_breaks_the_next_link(ledger: Ledger) -> None:
    lines = _lines(filled(ledger))
    e = verify_lines(lines)[0]
    body = dict(e.body, payload=dict(e.body["payload"], probability=0.9))
    forged = Entry.make(0, GENESIS, "forecast", body).to_line()
    _write(ledger, [forged, *lines[1:]])
    with pytest.raises(LedgerIntegrityError, match="line 2: prev_hash"):
        ledger.state()


@pytest.mark.parametrize("change", ["delete", "swap", "duplicate", "whitespace", "torn"])
def test_structural_edits_are_detected(ledger: Ledger, change: str) -> None:
    lines = _lines(filled(ledger))
    if change == "delete":
        lines = [lines[0], lines[2]]
    elif change == "swap":
        lines = [lines[1], lines[0], lines[2]]
    elif change == "duplicate":
        lines = [lines[0], lines[0], *lines[1:]]
    elif change == "whitespace":
        lines = [lines[0].replace(",", ", ", 1), *lines[1:]]
    if change == "torn":
        ledger.path.write_text(ledger.path.read_text()[:-5])
    else:
        _write(ledger, lines)
    with pytest.raises(LedgerIntegrityError):
        ledger.state()


def test_cutting_the_tail_needs_the_expected_head(ledger: Ledger) -> None:
    head = filled(ledger).state().head
    _write(ledger, _lines(ledger)[:2])
    ledger.state()  # a shorter chain is still a valid chain on its own
    with pytest.raises(LedgerIntegrityError, match="entries lost from the end"):
        ledger.state(expected_head=head)


@settings(max_examples=60, deadline=None)
@given(pos=st.integers(min_value=0, max_value=10_000), char=st.sampled_from("0123456789az"))
def test_any_single_character_change_is_detected(tmp_path_factory: pytest.TempPathFactory,
                                                 pos: int, char: str) -> None:  # fmt: skip
    ledger = filled(Ledger(tmp_path_factory.mktemp("h") / "l.jsonl"))
    text = ledger.path.read_text()
    i = pos % (len(text) - 1)  # never the final newline
    if text[i] == char or text[i] == "\n":
        return
    ledger.path.write_text(text[:i] + char + text[i + 1 :])
    with pytest.raises(LedgerIntegrityError):
        ledger.state()


def test_integrity_error_is_part_of_the_framework_family() -> None:
    assert issubclass(LedgerIntegrityError, DataIntegrityError)
    assert issubclass(SealedForecastError, QuantResearchError)


# --------------------------------------------------------------------------- append-only


def test_append_only_check_accepts_growth_and_refuses_edits(ledger: Ledger) -> None:
    ledger.append_forecast(make_forecast("f1"))
    old = ledger.path.read_text()
    ledger.append_forecast(make_forecast("f2", at=T0 + timedelta(minutes=1)))
    new = ledger.path.read_text()
    assert_append_only(old, new)
    with pytest.raises(LedgerIntegrityError, match="removed"):
        assert_append_only(new, old)
    other = Ledger(ledger.path.with_name("other.jsonl"))
    other.append_forecast(make_forecast("f1", at=T0 + timedelta(seconds=1)))
    with pytest.raises(LedgerIntegrityError, match="changed"):
        assert_append_only(old, other.path.read_text())


def test_ledger_has_no_way_to_edit_or_delete() -> None:
    public = {n for n in dir(Ledger) if not n.startswith("_")}
    assert public == {"append_forecast", "append_resolution", "resolved_pairs", "state"}


def test_nothing_is_appended_to_a_broken_chain(ledger: Ledger) -> None:
    lines = _lines(filled(ledger))
    _write(ledger, [lines[1], lines[0], lines[2]])
    before = ledger.path.read_text()
    with pytest.raises(LedgerIntegrityError):
        ledger.append_forecast(make_forecast("f3", at=T0 + timedelta(hours=1)))
    assert ledger.path.read_text() == before


def test_duplicate_ids_and_backdated_entries_are_refused(ledger: Ledger) -> None:
    ledger.append_forecast(make_forecast("f1"))
    with pytest.raises(DuplicateForecastError):
        ledger.append_forecast(make_forecast("f1", at=T0 + timedelta(minutes=5)))
    with pytest.raises(LedgerIntegrityError, match="backwards"):
        ledger.append_forecast(make_forecast("f0", at=T0 - timedelta(minutes=5)))
    assert len(ledger.state().entries) == 1


# --------------------------------------------------------------------------- resolution rules


def test_resolution_rules(ledger: Ledger) -> None:
    ledger.append_forecast(make_forecast("f1"))
    with pytest.raises(ResolutionError, match="no forecast"):
        ledger.append_resolution(make_resolution("nope"))
    with pytest.raises(ResolutionError, match="before 2027-02-10"):
        ledger.append_resolution(make_resolution(at=datetime(2027, 2, 9, tzinfo=UTC)))
    with pytest.raises(ResolutionError, match="already available"):
        ledger.append_resolution(make_resolution(seen=T0 - timedelta(days=1)))
    wrong = replace(make_resolution(), dataset="CPILFESL")
    with pytest.raises(ResolutionError, match="rule says"):
        ledger.append_resolution(wrong)
    ledger.append_resolution(make_resolution())
    with pytest.raises(ResolutionError, match="already resolved"):
        ledger.append_resolution(make_resolution(at=datetime(2027, 3, 1, tzinfo=UTC)))


def test_sealed_forecast_cannot_be_resolved_or_scored_before_it_opens(ledger: Ledger) -> None:
    sealed = make_forecast("holdout", opens_on=date(2029, 1, 1))
    ledger.append_forecast(sealed)  # logging a sealed signal is always allowed
    with pytest.raises(SealedForecastError, match="sealed until 2029-01-01"):
        ledger.append_resolution(make_resolution("holdout"))
    with pytest.raises(SealedForecastError):
        ensure_open(sealed, date(2028, 12, 31))
    assert ledger.resolved_pairs(date(2028, 12, 31)) == []
    opened = datetime(2029, 1, 2, tzinfo=UTC)
    ledger.append_resolution(make_resolution("holdout", at=opened))
    assert [f.forecast_id for f, _ in ledger.resolved_pairs(date(2029, 1, 2))] == ["holdout"]


def test_hand_built_chain_that_resolves_a_sealed_forecast_early_fails(ledger: Ledger) -> None:
    sealed = make_forecast("holdout", opens_on=date(2029, 1, 1))
    early = make_resolution("holdout")
    e0 = Entry.make(0, GENESIS, "forecast", sealed.to_dict())
    e1 = Entry.make(1, e0.hash, "resolution", early.to_dict())
    _write(ledger, [e0.to_line(), e1.to_line()])
    with pytest.raises(LedgerIntegrityError, match="sealed"):
        ledger.state()


# --------------------------------------------------------------------------- record validation


@pytest.mark.parametrize(
    "build",
    [
        lambda: ProbabilityForecast(">=", 3.0, 1.2),
        lambda: ProbabilityForecast("==", 3.0, 0.5),  # type: ignore[arg-type]
        lambda: ProbabilityForecast(">=", float("nan"), 0.5),
        lambda: QuantileForecast((0.5, 0.05), (0.0, 1.0)),
        lambda: QuantileForecast((0.05, 0.95), (1.0, 0.0)),
        lambda: QuantileForecast((0.0, 0.5), (0.0, 1.0)),
        lambda: DistributionForecast("normal", {"loc": 0.0, "scale": -1.0}),
        lambda: DistributionForecast("student_t", {"loc": 0.0, "scale": 1.0, "df": 2.0}),
        lambda: DistributionForecast("cauchy", {"loc": 0.0, "scale": 1.0}),
        lambda: Horizon(0, "day"),
        lambda: replace(make_forecast(), created_at=datetime(2027, 1, 4)),
        lambda: replace(make_forecast(), source_commit="not-a-commit"),
        lambda: replace(make_forecast(), data_through=date(2027, 2, 1)),
    ],
)
def test_bad_records_cannot_be_built(build: object) -> None:
    with pytest.raises(InvalidForecastError):
        build()  # type: ignore[operator]


def test_event_outcome_follows_the_operator() -> None:
    assert ProbabilityForecast(">=", 3.0, 0.4).event_happened(3.0)
    assert not ProbabilityForecast(">", 3.0, 0.4).event_happened(3.0)
    assert ProbabilityForecast("<", 3.0, 0.4).event_happened(2.9)


# Re-pinned once in ADR-0073 (multi-observation rules), while the public ledger was still
# empty. From the first logged entry on, this value must never change again.
GOLDEN_HASH = "e50d7eacf6d685c453fe6332dc609a7be87560ebe5f2c04a02337aa83940541e"
