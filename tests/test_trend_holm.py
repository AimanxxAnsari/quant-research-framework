"""The Pillar 7 Holm table: right rows and columns read, and the known step-down answer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import MissingValuesError
from quant_research.studies import pillar7_holm


def _portfolio_csv(path: Path, rows: dict[str, tuple[float, float]]) -> None:
    """Write a results table with (mean_ann, p) per row plus decoy rows that must be ignored."""
    data = {name: {"mean_ann": m, "t": 1.0, "p": p} for name, (m, p) in rows.items()}
    for name in list(rows):
        data[name + " to 2008"] = {"mean_ann": 0.01, "t": 1.0, "p": 0.9}
        data[name + " from 2009"] = {"mean_ann": 0.02, "t": 1.0, "p": 0.9}
    data["decoy x3"] = {"mean_ann": 9.0, "t": 9.0, "p": 1e-12}
    pd.DataFrame(data).T.to_csv(path)


def _fake_reports(out: Path, p: dict[str, float]) -> None:
    _portfolio_csv(out / "fx_carry.csv", {"top_bottom x1": (0.03, p["H1"])})
    _portfolio_csv(out / "bond_carry.csv", {"top_bottom x1": (0.0, p["H3"])})
    _portfolio_csv(out / "momentum.csv", {"xs_top_bottom x1": (0.01, p["H4a"]),
                                          "trend_all x1": (0.08, p["H4b"])})  # fmt: skip
    # H2 must come from p_vs_one; the b = 0 test sits in a column that should never be read.
    fama = pd.DataFrame(
        {"slope": [-0.2, -0.3, -0.8], "t_vs_one": [-3.0, -2.0, -1.0],
         "p_vs_one": [p["H2"], 0.5, 0.5], "p": [0.999, 0.999, 0.999]},
        index=["pooled (fixed effects)", "pooled to 2008", "pooled from 2009"],
    )  # fmt: skip
    fama.to_csv(out / "fama.csv")
    for name in ("fx_meta.json", "bond_meta.json", "momentum_meta.json"):
        (out / name).write_text(json.dumps({"data_through": "2026-10-01"}), encoding="utf-8")


def test_holm_matches_a_hand_computed_step_down(tmp_path: Path) -> None:
    # Sorted: H4b 0.001, H2 0.01, H1 0.02, H4a 0.04, H3 0.03 -> H3 is fourth, H4a fifth.
    p = {"H1": 0.02, "H2": 0.01, "H3": 0.03, "H4a": 0.04, "H4b": 0.001}
    _fake_reports(tmp_path, p)
    table = pillar7_holm.holm_table(tmp_path)
    # 5*0.001, 4*0.01, 3*0.02, 2*0.03, then max(0.06, 1*0.04) carries the 0.06 forward.
    expected = {"H4b": 0.005, "H2": 0.04, "H1": 0.06, "H3": 0.06, "H4a": 0.06}
    for test, value in expected.items():
        assert table.loc[test, "p_holm"] == pytest.approx(value, abs=1e-12)
    assert list(table.index[table["rejects"]]) == ["H2", "H4b"]
    assert table.loc["H2", "estimate"] == pytest.approx(-0.2)
    assert table.loc["H2", "from_2009"] == pytest.approx(-0.8)
    assert table.loc["H4b", "to_2008"] == pytest.approx(0.01)


def test_adjusted_p_never_below_unadjusted_and_capped_at_one(tmp_path: Path) -> None:
    _fake_reports(tmp_path, {"H1": 0.5, "H2": 0.6, "H3": 0.7, "H4a": 0.9, "H4b": 0.3})
    table = pillar7_holm.holm_table(tmp_path)
    assert (table["p_holm"] >= table["p"] - 1e-15).all()
    assert table["p_holm"].max() == pytest.approx(1.0)
    assert not table["rejects"].any()
    assert "0 of 5" in pillar7_holm.summary_text(table)


def test_missing_p_value_fails_loudly(tmp_path: Path) -> None:
    _fake_reports(tmp_path, {"H1": np.nan, "H2": 0.01, "H3": 0.5, "H4a": 0.5, "H4b": 0.01})
    with pytest.raises(MissingValuesError):
        pillar7_holm.holm_table(tmp_path)


def test_summary_and_tables_name_every_test(tmp_path: Path) -> None:
    _fake_reports(tmp_path, {"H1": 0.01, "H2": 0.001, "H3": 0.5, "H4a": 0.4, "H4b": 0.0001})
    table = pillar7_holm.holm_table(tmp_path)
    text = pillar7_holm.summary_text(table)
    assert "H1, H2 and H4b" in text and "forward-premium puzzle" in text
    for md in (pillar7_holm.holm_md(table), pillar7_holm.split_md(table)):
        assert all(f"| {t} |" in md for t in ("H1", "H2", "H3", "H4a", "H4b"))
