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
