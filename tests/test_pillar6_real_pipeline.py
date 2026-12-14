"""The whole Pillar 6 real-data pipeline on synthetic markets (no warehouse is read).

The loaders are replaced by simulated pairs and curves, so every registered trial, the screen,
the engine check and the six tests run end to end exactly as they will on real data.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
import pytest

from quant_research.backtest.market import Market
from quant_research.pairs.simulate import CurveSpec, PairSpec, simulate_curve, simulate_pair
from quant_research.studies import pillar6_real as P
from quant_research.studies import pillar6_real_data as D

N = D.N_FORM + 300
IDX = pd.bdate_range("2003-01-01", periods=N)
COINTEGRATED = {("AUD", "NZD"), ("NOK", "SEK"), ("AUD", "CAD"), ("NZD", "CAD"),
                ("EUR", "GBP"), ("EUR", "CHF")}  # fmt: skip
TENOR_COL = {2: 0, 3: 1, 5: 2, 7: 3, 10: 4, 20: 5, 30: 6}


def fake_pair(_settings, y: str, x: str) -> D.PairData:
    rng = np.random.default_rng(zlib.crc32(f"{y}{x}".encode()))
    if (y, x) in COINTEGRATED:
        p = simulate_pair(PairSpec(n=N, beta=0.8, half_life=5.0), rng)
        ly, lx = p.y, p.x
    else:
        ly, lx = (np.cumsum(rng.normal(0, 0.006, N)) for _ in range(2))
    close = pd.DataFrame({y: np.exp(ly), x: np.exp(lx)}, index=IDX)
    m = Market(open=close.copy(), close=close, asset_class={y: "fx", x: "fx"},
               asset_rate=pd.DataFrame(1.5, index=IDX, columns=close.columns),
               asset_day_count={y: 360, x: 360}, cash_rate=pd.Series(2.0, index=IDX))  # fmt: skip
    return D.PairData(y, x, m, np.ones(N, dtype=bool))


CURVE = simulate_curve(CurveSpec(n_days=N), np.random.default_rng(7)).yields / 100.0


def fake_fly(_settings, legs: tuple[int, int, int]) -> D.FlyData:
    cols = [D.INDEX_ID[t] for t in legs]
    rng = np.random.default_rng(sum(legs))
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, (N, 3)), axis=0))
    close = pd.DataFrame(px, index=IDX, columns=cols)
    m = Market(
        open=close.copy(),
        close=close,
        asset_class=dict.fromkeys(cols, "etf"),
        asset_rate=pd.DataFrame(0.0, index=IDX, columns=cols),
        asset_day_count=dict.fromkeys(cols, 360),
        cash_rate=pd.Series(2.0, index=IDX),
    )
    ylds = pd.DataFrame(CURVE[:, [TENOR_COL[t] for t in legs]], index=IDX)
    return D.FlyData(legs, m, ylds, np.ones(N, dtype=bool))


@pytest.fixture(scope="module")
def result():
    mp = pytest.MonkeyPatch()
    mp.setattr(P, "load_pair", fake_pair)
    mp.setattr(P, "load_fly", fake_fly)
    mp.setattr(P, "load_settings", lambda: None)
    try:
        col, desc, picks = P.collect("2019-12-31", workers=1)
        table, summary = P.analyse(col, "2019-12-31")
    finally:
        mp.undo()
    return col, desc, picks, table, summary


def test_every_registered_trial_and_twin_has_returns(result) -> None:
    _, _, _, table, summary = result
    assert len(table) == 146
    assert set(table["variant"]) == {"plain", "stop"}
    assert table.groupby("family").size().to_dict() == {"curve": 48, "fx-short": 84,
                                                         "fx-screen": 14}  # fmt: skip
    assert summary["trials"] == 73


def test_engine_check_covers_the_sample_and_agrees(result) -> None:
    col, _, _, _, summary = result
    assert summary["engine_check"]["trials"] >= 10
    assert summary["engine_check"]["max_gap"] < 1e-10


def test_screen_picks_the_cointegrated_pairs(result) -> None:
    _, _, picks, _, _ = result
    traded = picks[picks["count"] > 0]
    assert len(traded) > 0
    truth = {f"{y}/{x}" for y, x in COINTEGRATED}
    for s in traded["selected"]:
        chosen = set(s.split())
        # every true pair passes; Holm keeps strays rare (one random-walk path in this seed
        # happens to look cointegrated, and the windows share most of their formation data)
        assert truth <= chosen and len(chosen - truth) <= 1


def test_descriptives_and_all_tests_present(result) -> None:
    _, desc, _, _, summary = result
    assert set(desc["asset"]) == {f"{y}/{x}" for y, x in D.SHORT_LIST}
    for key in ("h1_h2", "h3", "h4", "h5", "h6"):
        assert key in summary
    for fam in ("curve", "fx-short", "fx-screen"):
        assert 0 <= summary["h1_h2"][fam]["spa_p_holm"] <= 1
        assert 0 <= summary["h6"][fam]["p_holm"] <= 1


def test_report_renders_from_the_results(result, tmp_path) -> None:
    import json

    from quant_research.data.settings import Settings
    from quant_research.studies import pillar6_real_report as Rep

    col, _, _, table, summary = result
    s = Settings(root=tmp_path, data_dir=tmp_path / "data", config_dir=tmp_path)
    dev = P.report_dir(s)
    dev.mkdir(parents=True)
    table.to_csv(dev / "trials.csv")
    (dev / "summary.json").write_text(json.dumps(summary, default=str))
    P.cache_dir(s).mkdir(parents=True)
    col.frames(1.0).to_parquet(P.cache_dir(s) / "returns_x1.parquet")
    text = Rep.block(s)
    assert "Tests per family" in text and "Engine check" in text
    for f in ("real_trials", "real_cumulative"):
        assert (tmp_path / Rep.FIG / f"{f}.png").exists()
        assert (tmp_path / Rep.FIG / f"{f}-dark.png").exists()
    rejected = [f for f in ("curve", "fx-short", "fx-screen")
                if summary["h1_h2"][f]["reject_no_skill"]]  # fmt: skip
    assert ("no family passes the SPA test" in text) == (not rejected)
