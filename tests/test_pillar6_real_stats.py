"""Pillar 6 tests H1 to H6 and the study driver, on synthetic returns only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import ConfigError
from quant_research.studies import pillar6_real as P
from quant_research.studies import pillar6_real_stats as S
from quant_research.studies.pillar6_real_data import COST_MULTIPLIERS

T = 1500


def _returns(strong: float = 0.0) -> dict[float, pd.DataFrame]:
    """Three families of noise trials; the first curve trial earns ``strong`` per day."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2005-01-03", periods=T)
    ids = [f"{fam}|a{i}|rule{j}|{v}" for fam, n in (("curve", 2), ("fx-short", 2), ("fx-screen", 1))
           for i in range(n) for j in range(3) for v in ("plain", "stop")]  # fmt: skip
    one = pd.DataFrame(rng.normal(0, 0.003, (T, len(ids))), index=idx, columns=ids)
    one.iloc[:, 0] += strong
    one.iloc[:200, 2] = np.nan  # a trial that starts later
    return {m: one - 1e-5 * m for m in COST_MULTIPLIERS}


def _activity(cols: list[str]) -> dict[str, dict[str, float]]:
    return {c: {"days in position": 500.0, "round trips": 50.0, "winning trips": 25.0,
                "worst trip": -0.01, "stops": 2.0} for c in cols}  # fmt: skip


@pytest.fixture(scope="module")
def planted() -> tuple[pd.DataFrame, pd.DataFrame]:
    by_cost = _returns(strong=0.0015)
    table = S.trial_table(by_cost, _activity(list(by_cost[1.0].columns)))
    return by_cost[1.0], table


def test_trial_table_has_every_trial_and_cost_level(planted) -> None:
    ret, table = planted
    assert len(table) == ret.shape[1]
    assert {f"sharpe x{m:g}" for m in COST_MULTIPLIERS} <= set(table.columns)
    late = table.loc[ret.columns[2]]
    assert late["days"] == T - 200  # own trading days only
    assert (table["sharpe x3"] < table["sharpe x0"]).all()


def test_planted_skill_is_found_and_noise_is_not(planted) -> None:
    ret, table = planted
    out = S.h1_h2(ret, table.copy())
    assert out["curve"]["spa_p"] < 0.01 and out["curve"]["reject_no_skill"]
    assert ret.columns[0] in out["curve"]["stepm_survivors"]
    assert out["fx-short"]["stepm_survivors"] == []


def test_never_traded_trials_are_counted_not_tested(planted) -> None:
    ret, table = planted
    flat = ret.copy()
    flat["fx-short|a0|rule0|plain"] = 0.0  # one fx-short trial never trades
    assert S.h1_h2(flat, table.copy())["fx-short"]["never traded"] == 1


def test_deflated_sharpe_and_pbo(planted) -> None:
    ret, table = planted
    h3 = S.h3(ret, table)
    assert h3["curve"]["best"] == ret.columns[0] and h3["curve"]["passes"]
    assert 1.0 <= h3["fx-short"]["n_effective"] <= 6.0
    h4 = S.h4(ret)
    assert set(h4) == set(S.FAMILIES) and all(0 <= v["pbo"] <= 1 for v in h4.values())


def test_cost_sweep_shares(planted) -> None:
    _, table = planted
    h5 = S.h5(table)
    assert h5.loc[("curve", "plain"), "sharpe x0"] >= h5.loc[("curve", "plain"), "sharpe x3"]


def test_identical_twins_show_no_stop_effect() -> None:
    by_cost = _returns()
    one = by_cost[1.0]
    for c in one.columns[1::2]:  # make every twin equal to its trial
        one[c] = one[c.replace("|stop", "|plain")]
    table = S.trial_table(by_cost, {})
    out = S.h6(one, table)
    for fam in S.FAMILIES:
        assert out[fam]["difference"] == 0.0 and out[fam]["p"] == 1.0
    assert out["per_trial"]["median_difference"] == 0.0


def test_registered_trial_count_and_engine_sample() -> None:
    ids = P.all_trials()
    assert len(ids) == 73 and len(set(ids)) == 73
    sample = P.engine_sample()
    assert sample == P.engine_sample()  # seeded
    assert sum(s.endswith("|plain") for s in sample) == 7
    assert sum(s.endswith("|stop") for s in sample) == 7


def test_screen_labels_end_with_the_period() -> None:
    labels = P._screen_labels("2019-12-31")
    assert labels[0] == "1971H1" and labels[-1] == "2019H2"


def test_refuses_to_run_without_the_registration_tag(tmp_path) -> None:
    class Fake:
        root = tmp_path

    with pytest.raises(ConfigError, match="not tagged"):
        P.guard(Fake())  # type: ignore[arg-type]


def test_family_matrix_uses_only_that_familys_trading_days() -> None:
    idx = pd.bdate_range("2000-01-03", periods=10)
    ret = pd.DataFrame(
        {
            "curve|a|r|plain": [0.01] * 10,
            "fx-short|b|r|plain": [np.nan] * 4 + [0.02] * 6,
            "fx-short|c|r|plain": [np.nan] * 6 + [0.03] * 4,
        },
        index=idx,
    )
    m = S.family_matrix(ret, "fx-short")
    assert m.index[0] == idx[4] and len(m) == 6  # not the curve's earlier days
    assert m.iloc[0].tolist() == [0.02, 0.0]  # a trial not yet trading counts as cash
    assert len(S.family_matrix(ret, "curve")) == 10
