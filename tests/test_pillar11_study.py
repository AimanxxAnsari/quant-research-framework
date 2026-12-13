"""Pillar 11 simulation study: small runs have the right shape and the text is computed."""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.studies import pillar11 as p11
from quant_research.studies import pillar11_proxy as px


@pytest.fixture(scope="module")
def small() -> tuple:  # type: ignore[type-arg]
    scale = px.scale_study(n=20_000)
    rank = px.ranking_study(reps=2, mcs_reps=50)
    size = px.dm_size_study(reps=20)
    return scale, rank, size


def test_scale_table_covers_every_loss_and_horizon(small: tuple) -> None:  # type: ignore[type-arg]
    scale = small[0]
    assert len(scale) == len(px.LOSS_NAMES) * len(px.HORIZONS)
    q = scale[scale["loss"] == "QLIKE"]
    assert np.allclose(q["closed_form"], 1.0)
    assert ((scale["garch_t"] > 0) & (scale["garch_t"] < 5)).all()


def test_ranking_rows_and_tables_have_the_right_shape(small: tuple) -> None:  # type: ignore[type-arg]
    rank = small[1]
    assert len(rank) == 2 * len(px.RANK_HORIZONS) * len(px.LOSS_NAMES)
    assert set(rank["winner"]) <= set(px.CANDIDATES)
    w = px.win_shares(rank, 1)
    assert np.allclose(w.sum(), 1.0)
    t = px.tests_table(rank)
    assert ((t >= 0) & (t <= 1)).all().all()


def test_block_is_fully_generated(small: tuple) -> None:  # type: ignore[type-arg]
    text = p11.block(*small)
    assert "nan" not in text.lower()
    prose = [line for line in text.splitlines() if not line.startswith("$$")]
    assert not any("{" in line for line in prose)  # every placeholder was filled
    assert "<picture>" in text
