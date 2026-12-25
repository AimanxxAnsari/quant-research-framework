"""Pillar 10 simulation study: small runs have the right shape and the text is computed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.studies import pillar10 as p10
from quant_research.studies import pillar10_sim as sim


@pytest.fixture(scope="module")
def small() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return p10.run_all(sim.SimConfig(windows=(24, 60, 120, 600), reps=4))


def test_grid_is_complete_and_has_no_failures(small: tuple) -> None:  # type: ignore[type-arg]
    longs, shorts, refs = small
    assert len(longs) == 2 * 4 * len(sim.long_only_methods())
    assert len(shorts) == 2 * 4 * len(sim.unconstrained_methods())
    assert longs["failures"].sum() == 0 and shorts["failures"].sum() == 0
    # nothing beats the true long-only optimum on average
    for key in p10.MARKETS:
        d = longs[longs["market"] == key]
        assert (d["mean Sharpe"] <= refs.loc["max Sharpe, long only", key] + 1e-12).all()
        assert (d["CE loss, % a year"] >= -1e-9).all()


def test_same_seed_gives_the_same_numbers() -> None:
    cfg = sim.SimConfig(windows=(60,), reps=3)
    a, _ = sim.run_grid(sim.long_only_methods(), cfg)
    b, _ = sim.run_grid(sim.long_only_methods(), cfg)
    pd.testing.assert_frame_equal(a, b)


def test_first_window_beating_needs_to_stay_ahead() -> None:
    t = pd.DataFrame({24: [0.5, 0.6, 0.4, 0.4], 60: [0.5, 0.4, 0.6, 0.6],
                      120: [0.5, 0.7, 0.7, 0.3]}, index=["1/N", "a", "b", "c"])  # fmt: skip
    out = sim.first_window_beating(t)
    assert out["a"] == 120 and out["b"] == 60 and np.isnan(out["c"])


def test_block_is_fully_generated(small: tuple) -> None:  # type: ignore[type-arg]
    text = p10.block(*small, reps=4)
    assert "nan" not in text.lower()
    prose = [line for line in text.splitlines() if "$" not in line]  # maths has braces
    assert not any("{" in line for line in prose)
    assert text.count("<picture>") == 2
