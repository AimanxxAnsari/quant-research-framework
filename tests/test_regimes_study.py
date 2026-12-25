"""Pillar 13 simulation study: a tiny run has the right shape, and the text is computed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.studies import pillar13 as p13
from quant_research.studies import pillar13_sim as sim

SMALL = sim.SimConfig(reps=1, n_days=900, min_train=400, refit_every=63, workers=1)


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    t = sim.run_study(SMALL)
    t["events"] = p13.aggregate_events(t["events"])
    return t


def test_every_market_and_rule_is_present(tables: dict[str, pd.DataFrame]) -> None:
    assert list(tables["paths"]["scenario"]) == list(sim.SCENARIOS)
    rules = tables["rules"]
    assert len(rules) == len(sim.TRADED) * len(sim.RULES)
    assert set(rules["rule"]) == set(sim.RULES)
    assert np.isfinite(rules["sharpe"]).all()
    bh = rules[rules["rule"] == "buy and hold"]
    assert np.allclose(bh["invested"], 1.0)


def test_only_markets_with_states_get_delays(tables: dict[str, pd.DataFrame]) -> None:
    assert set(tables["delays"]["scenario"]) <= {"regimes", "vol regimes"}
    assert set(tables["delays"]["method"]) <= set(sim.METHODS)


def test_simulation_is_reproducible() -> None:
    a, _ = sim.simulate("GARCH", 500, 7)
    b, _ = sim.simulate("GARCH", 500, 7)
    assert np.array_equal(a, b)
    x, s = sim.simulate("vol regimes", 500, 7)
    assert s is not None and x.size == s.size == 500


def test_pair_differences_are_paired(tables: dict[str, pd.DataFrame]) -> None:
    pairs = p13.pair_differences(tables["rules"])
    assert len(pairs) == len(sim.TRADED) * len(p13.PAIRS)
    r = tables["rules"].set_index(["scenario", "rule"])["sharpe"]
    first = pairs.iloc[0]
    a, b = p13.PAIRS[0]
    assert first["mean"] == pytest.approx(r[(first["market"], a)] - r[(first["market"], b)])


def test_block_is_fully_generated(tables: dict[str, pd.DataFrame]) -> None:
    # one path per market leaves some delays undefined, so fill them for the text check only
    t = dict(tables)
    t["delays"] = t["delays"].assign(delay=t["delays"]["delay"].fillna(0.0))
    text = p13.block(t, SMALL)
    prose = [line for line in text.splitlines() if not line.startswith("$$")]
    assert not any("{" in line or "}" in line for line in prose)
    assert "<picture>" in text
    assert "Step 13.3" in text  # (one path gives no interval, so "nan" is checked on the real run)
