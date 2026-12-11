"""Pillar 6 pair-test study: small runs have the right shape and the text is computed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.studies import pillar6_tests as p6


def test_small_study_runs_and_the_block_is_filled() -> None:
    size = p6.size_study(reps=40)
    pw = p6.power_study(reps=10)
    sel = p6.selection_study(reps=1)
    assert size.shape == (4, len(p6.LENGTHS))
    assert ((size >= 0) & (size <= 1)).all().all()
    assert len(pw) == len(p6.LENGTHS) * len(p6.HALF_LIVES)
    assert set(sel["key"]) == set(p6.SELECTORS)
    block = p6._block(size, pw, sel)
    assert "nan" not in block.lower()
    assert "{" not in block  # every placeholder was filled


def test_universe_holds_the_true_pairs_and_noise() -> None:
    df, truth = p6._universe(1, 300)
    assert df.shape == (300, 2 * p6.N_TRUE + p6.N_NOISE)
    assert len(truth) == p6.N_TRUE
    assert all(len(t) == 2 and t <= set(df.columns) for t in truth)
    assert np.isfinite(df.to_numpy()).all()


def test_selection_table_reads_the_counts() -> None:
    sel = pd.DataFrame(
        [
            {"key": k, "days": d, "true": 1.0, "false": 2.0}
            for k in p6.SELECTORS
            for d in p6.SELECT_DAYS
        ]  # fmt: skip
    )
    tab = p6._selection_table(sel)
    assert tab.shape == (len(p6.SELECTORS), 2 * len(p6.SELECT_DAYS))
    assert (tab.filter(like="true") == 1.0).all().all()


def test_hedge_study_notes_are_computed_from_the_tables() -> None:
    from quant_research.studies import pillar6_hedge as ph

    track = ph.tracking_study(reps=1)
    hl = ph.half_life_study(reps=20)
    assert list(track.columns) == list(ph.METHODS) and len(track) == len(ph.SETTINGS)
    assert (track.to_numpy() > 0).all()
    assert hl.shape == (len(ph.HL_WINDOWS), 2 * len(ph.HL_TRUE))
    note = ph._tracking_notes(ph._as_table(track))
    assert f"of {len(ph.SETTINGS)} settings" in note and "nan" not in note
    assert "nan" not in ph._half_life_notes(ph._as_table(hl))


def test_pca_study_runs_small_and_reads_its_own_numbers() -> None:
    from quant_research.studies import pillar6_pca as pp

    pan = pp.panel_study(reps=1)
    assert pan.shape == (len(pp.FILTERS), 3)
    assert ((pan.iloc[:, :2] >= 0) & (pan.iloc[:, :2] <= 1)).all().all()
    cur = pp.curve_study()
    assert len(cur) == len(pp.CurveSpec().tenors)
    assert cur["corr with true noise"].between(-1, 1).all()


def test_copula_study_runs_small_and_hits_the_target_tau() -> None:
    from quant_research.pairs.copula import FAMILIES
    from quant_research.studies import pillar6_copula as pc

    for fam in FAMILIES:
        assert pc.copula_at_tau(fam, 0.4).tau() == pytest.approx(0.4, abs=1e-6)
    sel = pc.selection_study(reps=1)
    assert len(sel) == len(FAMILIES) * len(pc.TAUS) * len(pc.LENGTHS)
    assert sel["picked"].isin([0.0, 1.0]).all()
    assert pc._table(sel).shape == (len(FAMILIES), len(pc.TAUS) * len(pc.LENGTHS))
