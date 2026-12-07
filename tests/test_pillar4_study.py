"""The Pillar 4 study set-up matches its pre-registration, and its tests run end to end."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from quant_research.backtest.trial_log import run_manifest
from quant_research.studies import pillar4_tests as T
from quant_research.studies.pillar4_grid import (
    CURRENCIES,
    DEV_END,
    HOLDOUT_START,
    PUBLIC,
    rules_for,
    trial_id,
)
from quant_research.studies.pillar4_trials import VARIANTS, AssetTrials

PREREGISTERED_PER_ASSET = {  # PREREGISTRATION.md, section 3
    "MA crossover": 11,
    "price vs MA": 3,
    "channel breakout": 4,
    "filter rule": 4,
    "time-series momentum": 4,
    "MACD": 3,
    "RSI": 4,
    "Bollinger bands": 6,
    "Parabolic SAR": 3,
    "Heikin-Ashi": 3,
    "Awesome Oscillator": 2,
    "shooting star": 6,
    "Dual Thrust (daily)": 6,
    "stochastic oscillator": 2,
}


def test_grid_matches_the_preregistration_and_its_deviation():
    # the full 14-family grid as registered; since 2026-12-07 only families 1-8 run on any asset
    assert len(PREREGISTERED_PER_ASSET) == 14 and sum(PREREGISTERED_PER_ASSET.values()) == 61
    assert len(PUBLIC) == 5 and len(CURRENCIES) == 9
    close_based = {k: PREREGISTERED_PER_ASSET[k] for k in list(PREREGISTERED_PER_ASSET)[:8]}
    for asset in (*PUBLIC, *CURRENCIES):
        assert Counter(r.family for r in rules_for(asset)) == close_based
    all_ids = [trial_id(r) for a in PUBLIC + CURRENCIES for r in rules_for(a)]
    assert len(all_ids) == len(set(all_ids)) == 546
    assert all(not r.allow_short for a in PUBLIC for r in rules_for(a))
    assert all(r.allow_short for r in rules_for("JPY"))
    assert DEV_END == "2023-11-30" and HOLDOUT_START == "2023-12-01"


def _fake(asset: str, cls: str, skill: int | None, seed: int) -> AssetTrials:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=1600)
    ids = [f"{asset}|rule|p={i}" for i in range(6)]
    data = rng.normal(0, 0.005, (len(idx), 6))
    if skill is not None:
        data[:, skill] += 0.002
    sharpe = pd.DataFrame(
        {v: data.mean(axis=0) / data.std(axis=0, ddof=1) * np.sqrt(252) for v in VARIANTS},
        index=ids,
    )
    return AssetTrials(asset, cls, pd.DataFrame(data, index=idx, columns=ids), sharpe)


def test_six_tests_run_and_find_a_planted_skilled_trial():
    results = [
        _fake("A", "bond_oil", 2, 1),
        _fake("B", "bond_oil", None, 2),
        _fake("C", "fx", None, 3),
    ]
    table = T.trial_table(results)
    h12 = T.h1_h2(results, table)
    assert h12["bond_oil"]["spa_p"] < 0.01 and "A|rule|p=2" in h12["bond_oil"]["stepm_survivors"]
    assert "A|rule|p=2" in h12["bhy_survivors"]
    h3 = T.h3(results, table)
    assert h3["bond_oil"]["best"] == "A|rule|p=2" and h3["bond_oil"]["passes"]
    assert not h3["fx"]["passes"]
    per_asset = T.h4_h5(results)
    assert per_asset.loc["A", "PBO"] < 0.1
    assert per_asset.loc["A", "walk-forward OOS Sharpe"] > 2
    assert set(T.h6(table).index) == {"bond_oil", "fx"}


def test_manifest_records_code_and_data(settings):
    settings.clean_dir.mkdir(parents=True)
    pd.DataFrame({"date": pd.to_datetime(["2026-01-02", "2026-01-05"])}).to_parquet(
        settings.clean_dir / "prices.parquet"
    )
    m = run_manifest(settings, {"stage": "test"})
    assert m["data_through"] == "2026-01-05" and m["stage"] == "test"
    assert len(m["data_sha256"]["prices.parquet"]) == 64
    assert len(m["git_commit"]) == 40 and isinstance(m["uncommitted_files"], list)


def test_holdout_splits_step_yearly_from_the_holdout_start():
    from quant_research.studies.pillar4_holdout import holdout_splits

    idx = pd.bdate_range("2019-01-01", "2023-06-30")
    splits = holdout_splits(idx, "2021-12-01", step=252)
    first = idx.searchsorted(pd.Timestamp("2021-12-01"))
    assert splits[0].train[-1] == first - 1 and splits[0].test[0] == first
    assert all(s.train[0] == 0 and s.train[-1] + 1 == s.test[0] for s in splits)  # expanding
    tested = np.concatenate([s.test for s in splits])
    assert tested[0] == first and tested[-1] == len(idx) - 1 and len(set(tested)) == len(tested)


def test_consistency_check_catches_a_leak():
    import pytest

    from quant_research.errors import DataIntegrityError
    from quant_research.studies.pillar4_holdout import check_consistency

    dev = _fake("A", "bond_oil", None, 1)
    longer = pd.concat(
        [dev.active, dev.active.iloc[-5:].set_axis(pd.bdate_range("2012-01-02", periods=5))]
    )
    full = AssetTrials("A", "bond_oil", longer, dev.sharpe)
    assert check_consistency([full], [dev]) == 0.0
    leaked = longer.copy()
    leaked.iloc[10, 0] += 1e-6  # a development-period return that changed
    with pytest.raises(DataIntegrityError):
        check_consistency([AssetTrials("A", "bond_oil", leaked, dev.sharpe)], [dev])


def test_walk_forward_holdout_keeps_a_skilled_rule():
    from quant_research.studies import pillar4_holdout as H

    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", "2024-12-31")
    data = rng.normal(0, 0.005, (len(idx), 4))
    data[:, 1] += 0.002
    ids = [f"Z|rule|p={i}" for i in range(4)]
    trials = AssetTrials("Z", "fx", pd.DataFrame(data, index=idx, columns=ids), pd.DataFrame())
    wf = H.walk_forward_holdout([trials])
    assert (
        set(wf.loc["Z", "picks"].split(" ; ")) == {"rule|p=1"} and wf.loc["Z", "holdout Sharpe"] > 2
    )


def test_guard_refuses_on_uncommitted_changes(settings, tmp_path, monkeypatch):
    import pytest

    from quant_research.errors import ConfigError
    from quant_research.studies import pillar4_holdout as H

    monkeypatch.setattr(H, "_git", lambda root, *a: "" if a[0] != "ls-files" else "x")
    monkeypatch.setattr(H, "report_dir", lambda s, stage="development": tmp_path / stage)
    H.guard(settings)  # committed, clean, never opened: allowed
    (tmp_path / "holdout").mkdir()
    with pytest.raises(ConfigError, match="already been opened"):
        H.guard(settings)
    monkeypatch.setattr(H, "_git", lambda root, *a: "" if a[0] == "ls-files" else "")
    with pytest.raises(ConfigError, match="committed"):
        H.guard(settings)


def test_holdout_b_freezes_the_best_trial_per_asset_and_refuses_to_open_early(
    tmp_path, monkeypatch
):
    import json

    import pytest

    from quant_research.data.settings import Settings
    from quant_research.errors import ConfigError
    from quant_research.studies import pillar4_holdout as H
    from quant_research.studies.pillar4_holdout import forward_guard, freeze_forward

    settings = Settings(root=tmp_path, data_dir=tmp_path / "data", config_dir=tmp_path)

    a, c = _fake("A", "bond_oil", 2, 1), _fake("C", "fx", None, 3)
    frozen = freeze_forward([a, c], ["A|rule|p=2"], "2026-12-03")
    assert frozen["best_per_asset"]["A"] == "A|rule|p=2"  # the planted skilled trial
    assert set(frozen["best_per_asset"]) == {"A", "C"}
    assert frozen["not_before"] == "2027-12-01" and frozen["frozen_through"] == "2026-12-03"
    with pytest.raises(ConfigError):  # nothing frozen and committed in a fresh data folder
        forward_guard(settings, pd.Timestamp("2028-01-01"))
    folder = tmp_path / "reports" / "pillar4" / "holdout"
    folder.mkdir(parents=True)
    (folder / H.FROZEN).write_text(json.dumps(frozen))
    monkeypatch.setattr(H, "_git", lambda root, *args: "tracked" if args[0] == "ls-files" else "")
    with pytest.raises(ConfigError, match="before 2027-12-01"):
        forward_guard(settings, pd.Timestamp("2027-11-30"))
    assert forward_guard(settings, pd.Timestamp("2027-12-01")) == frozen
