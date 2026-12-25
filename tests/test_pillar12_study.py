"""Pillar 12 simulation study: small runs have the right shape and the text is computed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.studies import pillar12 as p12
from quant_research.studies import pillar12_sim as sim


@pytest.fixture(scope="module")
def small() -> tuple[pd.DataFrame, ...]:
    calls = sim.calls_table(n=400, n_sim=49)
    power = sim.detection_power(reps=4, n_sim=19)
    dens, _ = sim.density_table(n=500)
    bp = sim.berkowitz_power(reps=4)
    tail = sim.tail_table(n_long=20_000, n_short=500, reps=4)
    return calls, power, dens, bp, tail


def test_calls_table_decomposes_exactly(small: tuple[pd.DataFrame, ...]) -> None:
    calls = small[0]
    assert list(calls.index) == list(sim.CALLERS)
    gap = calls["Brier"] - (calls["MCB"] - calls["DSC"] + calls["UNC"])
    assert np.allclose(gap, 0.0, atol=1e-12)
    assert calls.loc["climatology", "DSC"] == pytest.approx(0.0, abs=1e-12)


def test_power_and_tail_tables_have_the_right_shape(small: tuple[pd.DataFrame, ...]) -> None:
    _, power, dens, bp, tail = small
    assert len(power) == len(sim.CALL_COUNTS) * len(sim.CALLERS)
    assert power["flagged"].between(0, 1).all() and bp["rejected"].between(0, 1).all()
    assert list(dens.index) == list(sim.DENSITIES)
    assert tail.loc["true GARCH variance", "pinball vs truth"] == pytest.approx(1.0)


def test_block_is_fully_generated(small: tuple[pd.DataFrame, ...]) -> None:
    text = p12.block(*small)
    assert "nan" not in text.lower()
    prose = [line for line in text.splitlines() if "$" not in line]  # LaTeX uses braces
    assert not any("{" in line for line in prose)  # every placeholder was filled
    assert text.count("<picture>") == 3


def test_simulation_is_reproducible() -> None:
    a = sim.calls_table(n=200, n_sim=19)
    b = sim.calls_table(n=200, n_sim=19)
    pd.testing.assert_frame_equal(a, b)
