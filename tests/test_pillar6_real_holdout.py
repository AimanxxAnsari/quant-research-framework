"""Pillar 6 holdout step on synthetic data: guard, consistency, selections, evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import ConfigError, DataIntegrityError
from quant_research.studies import pillar6_real_holdout as H
from quant_research.studies import pillar6_real_stats as S

IDX = pd.bdate_range("2015-01-01", "2021-12-31")


def _full() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ids = [f"{fam}|a|r{j}|{v}" for fam in S.FAMILIES for j in range(2) for v in ("plain", "stop")]
    return pd.DataFrame(rng.normal(0, 0.003, (len(IDX), len(ids))), index=IDX, columns=ids)


def _committed(full: pd.DataFrame) -> pd.DataFrame:
    dev = full.loc[:"2019-12-31"]
    rows = [{"trial": t, **S.split_id(t), "sharpe x1": S.annual_sharpe(dev[t])} for t in full]
    return pd.DataFrame(rows).set_index("trial")


def test_consistency_passes_when_history_is_unchanged() -> None:
    full = _full()
    assert H.check_consistency(full, _committed(full)) < 1e-12


def test_consistency_fails_when_the_past_changes() -> None:
    full = _full()
    committed = _committed(full)
    changed = full.copy()
    changed.iloc[10, 0] += 0.01
    with pytest.raises(DataIntegrityError, match="development result changed"):
        H.check_consistency(changed, committed)


def test_selection_falls_back_to_the_best_development_trial() -> None:
    full = _full()
    committed = _committed(full)
    summary = {"h1_h2": {f: {"stepm_survivors": [], "bhy_survivors": []} for f in S.FAMILIES}}
    summary["h1_h2"]["curve"]["stepm_survivors"] = ["curve|a|r1|plain"]
    picks = H.selections(summary, committed)
    assert picks["curve"] == ["curve|a|r1"]
    plain = committed[(committed["family"] == "fx-short") & (committed["variant"] == "plain")]
    assert picks["fx-short"] == [str(plain["sharpe x1"].idxmax()).rsplit("|", 1)[0]]


def test_evaluation_uses_only_holdout_days() -> None:
    full = _full()
    picks = {f: [f"{f}|a|r0"] for f in S.FAMILIES}
    out = H.evaluate(full, picks, "2020-01-01")
    assert out["start"] == "2020-01-01"
    row = out["curve"]["curve|a|r0"]["plain"]
    assert row["days"] == len(full.loc["2020-01-01":])
    assert row["low"] < row["sharpe"] < row["high"]
    assert 0 <= out["fx-screen"]["h6"]["p"] <= 1


def test_lo_interval_matches_the_iid_formula() -> None:
    r = np.random.default_rng(1).normal(0.0005, 0.01, 2520)
    out = S.lo_interval(r)
    sr = r.mean() / r.std(ddof=1)
    half = 1.959964 * np.sqrt((1 + sr**2 / 2) / len(r)) * np.sqrt(252)
    assert out["high"] - out["sharpe"] == pytest.approx(half)


def test_holdout_refuses_without_the_registration_tag(tmp_path) -> None:
    class Fake:
        root = tmp_path

    with pytest.raises(ConfigError, match="not tagged"):
        H.guard(Fake())  # type: ignore[arg-type]


def test_consistency_tolerates_tiny_numerical_drift() -> None:
    # a drift of the size seen after the 2026-12 system library change passes; a real change fails
    full = _full()
    committed = _committed(full)
    committed.iloc[0, committed.columns.get_loc("sharpe x1")] += 2e-8
    assert H.check_consistency(full, committed) == pytest.approx(2e-8, rel=1e-3)
    committed.iloc[0, committed.columns.get_loc("sharpe x1")] += 1e-5
    with pytest.raises(DataIntegrityError):
        H.check_consistency(full, committed)


def test_consistency_gaps_lists_every_trial_largest_first() -> None:
    full = _full()
    committed = _committed(full)
    committed.loc["curve|a|r1|stop", "sharpe x1"] += 3e-7
    gaps = H.consistency_gaps(full, committed)
    assert len(gaps) == len(committed)
    assert gaps.index[0] == "curve|a|r1|stop"
    assert gaps.iloc[0] == pytest.approx(3e-7, rel=1e-3)


# Synthetic run of the whole step: the registration guard and git are stubbed, the warehouse is
# never read, and `collect` returns simulated trial returns.


class _Col:
    def __init__(self, full: pd.DataFrame) -> None:
        self.full = full

    def frames(self, _mult: float) -> pd.DataFrame:
        return self.full


def _setup(tmp_path, monkeypatch, collect) -> object:
    import json

    from quant_research.data.settings import Settings
    from quant_research.studies import pillar6_real as P

    settings = Settings(root=tmp_path, data_dir=tmp_path / "data", config_dir=tmp_path)
    dev = P.report_dir(settings)
    dev.mkdir(parents=True)
    full = _full()
    _committed(full).to_csv(dev / "trials.csv")
    summary = {"h1_h2": {f: {"stepm_survivors": [], "bhy_survivors": []} for f in S.FAMILIES}}
    (dev / "summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(P, "guard", lambda _s: None)
    monkeypatch.setattr(
        P, "_git", lambda _root, *a: "x" if a[0] in ("ls-files", "rev-parse") else ""
    )
    monkeypatch.setattr(
        H, "run_manifest", lambda _s, extra=None: {"data_through": "2021-12-31", **(extra or {})}
    )
    monkeypatch.setattr(P, "collect", lambda _end: collect(full))
    return settings


def test_holdout_writes_marker_gaps_and_results(tmp_path, monkeypatch) -> None:
    import json

    settings = _setup(tmp_path, monkeypatch, lambda full: (_Col(full), None, None))
    res = H.run_holdout(settings)
    out = tmp_path / "reports" / "pillar6" / "holdout"
    marker = (out / H.STARTED).read_text()
    assert marker.startswith("commit x\n") and "started_utc" in marker
    gaps = pd.read_csv(out / H.GAPS, index_col="trial")
    assert len(gaps) == len(_full().columns) and gaps["sharpe gap"].max() < 1e-12
    saved = json.loads((out / "summary.json").read_text())
    assert saved["consistency_tolerance"] == H.CONSISTENCY_TOL
    assert saved["selections"] == res["selections"]
    with pytest.raises(ConfigError, match="already started"):
        H.run_holdout(settings)


def test_a_crash_after_the_marker_blocks_a_rerun(tmp_path, monkeypatch) -> None:
    def boom(_full):
        raise RuntimeError("simulated crash mid-run")

    settings = _setup(tmp_path, monkeypatch, boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        H.run_holdout(settings)
    out = tmp_path / "reports" / "pillar6" / "holdout"
    assert (out / H.STARTED).exists() and not (out / "summary.json").exists()
    with pytest.raises(ConfigError, match="already started"):
        H.run_holdout(settings)


def test_a_failed_consistency_check_still_records_the_gaps(tmp_path, monkeypatch) -> None:
    def drifted(full):
        changed = full.copy()
        changed.iloc[10, 0] += 0.01
        return _Col(changed), None, None

    settings = _setup(tmp_path, monkeypatch, drifted)
    with pytest.raises(DataIntegrityError):
        H.run_holdout(settings)
    out = tmp_path / "reports" / "pillar6" / "holdout"
    gaps = pd.read_csv(out / H.GAPS, index_col="trial")
    assert gaps["sharpe gap"].iloc[0] > H.CONSISTENCY_TOL
    assert not (out / "summary.json").exists()


def test_holdout_report_renders_from_the_files(tmp_path, monkeypatch) -> None:
    from quant_research.studies import pillar6_real_holdout_report as R

    settings = _setup(tmp_path, monkeypatch, lambda full: (_Col(full), None, None))
    assert R.block(settings) == ""  # not opened yet
    res = H.run_holdout(settings)
    text = R.block(settings)
    assert "holdout A (opened once)" in text and "p (Holm)" in text
    for name in ("real_holdout.png", "real_holdout-dark.png"):
        assert (tmp_path / R.FIG / name).exists()
    adj = R.h6_holm(res)
    raw = [res["holdout_a"][f]["h6"]["p"] for f in S.FAMILIES]
    assert all(a >= r for a, r in zip(adj.values(), raw, strict=True))
