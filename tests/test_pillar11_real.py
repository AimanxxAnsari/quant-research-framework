"""Pillar 11 real-data study plumbing: the 30Y scoring mask, the tag guard and the report.

No warehouse data is used: the report is exercised on fake result tables of the right shape.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import ConfigError
from quant_research.studies import pillar11_real as p11r
from quant_research.studies import pillar11_real_data as d
from quant_research.studies import pillar11_report as rep
from quant_research.studies.pillar11_real_run import BENCH, TARGET_MODEL

MODELS = ["GARCH-N", "GARCH-t", "GJR-N", "GJR-t", "EGARCH-N", "EGARCH-t", "HAR", "EWMA", "Roll21"]


# ---------------------------------------------------------------- registered constants


def test_registered_universe_and_starts() -> None:
    assert len(d.SERIES) == 16 and len(set(d.SERIES)) == 16
    assert d.FX_START["AUD"] == "1983-12-12" and d.FX_START["NZD"] == "1985-03-04"
    assert d.FX_START["SEK"] == "1992-11-19" and d.FX_START["NOK"] == "1992-12-10"
    assert d.asset_class("EUR") == "fx" and d.asset_class("UST10Y") == "treasury"
    assert d.maturity("UST30Y") == 30
    with pytest.raises(ConfigError):
        d.maturity("EUR")


def test_scoring_mask_drops_origins_whose_targets_touch_the_constructed_window() -> None:
    days = pd.bdate_range("2001-01-01", "2007-12-31")
    keep = pd.Series(d.scoring_mask("UST30Y", days, horizon=22), index=days)
    lo, hi = d.CONSTRUCTED_30Y
    first_in = int(np.searchsorted(days, lo))
    last_in = int(np.searchsorted(days, hi, side="right")) - 1
    assert keep.iloc[first_in - 23] and not keep.iloc[first_in - 22]  # 22 days ahead reach in
    assert not keep.iloc[first_in:last_in].any()
    assert keep.iloc[last_in]  # its targets all lie after the window
    assert d.scoring_mask("UST10Y", days).all()
    one = d.scoring_mask("UST30Y", days, horizon=1)
    assert one[first_in - 2] and not one[first_in - 1]


def test_guard_refuses_without_the_tag(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not tagged"):
        p11r.guard(SimpleNamespace(root=tmp_path))  # type: ignore[arg-type]


# ---------------------------------------------------------------- report on fake results


def _fake(seed: int = 0) -> dict[str, pd.DataFrame]:
    g = np.random.default_rng(seed)
    S = list(d.SERIES)
    mean_loss = pd.DataFrame(
        [
            {"series": s, "loss": ls, "horizon": h, "model": m, "mean_loss": -9 + g.normal(0, 0.01)}
            for s in S
            for ls in ("QLIKE", "MSE")
            for h in d.HORIZONS
            for m in MODELS
        ]
    )
    dm = []
    for s in S:
        for ls in ("QLIKE", "MSE"):
            for m in MODELS[1:]:
                for tag in (f"H2-{ls}", f"X22-{ls}"):
                    dm.append(
                        {
                            "series": s,
                            "test": tag,
                            "model": m,
                            "against": BENCH,
                            "mean_diff": g.normal(0, 0.01),
                            "stat": 0.0,
                            "p_value": g.uniform(),
                        }
                    )
            dm.append(
                {
                    "series": s,
                    "test": f"H3-{ls}",
                    "model": "GJR-t",
                    "against": "GARCH-t",
                    "mean_diff": g.normal(0, 0.01),
                    "stat": 0.0,
                    "p_value": g.uniform(),
                }
            )
    dm_df = p11r.with_holm(pd.DataFrame(dm))
    mcs = pd.DataFrame(
        [
            {
                "series": s,
                "loss": ls,
                "model": m,
                "mcs_p": g.uniform(),
                "included": bool(g.uniform() > 0.3),
            }
            for s in S
            for ls in ("QLIKE", "MSE")
            for m in MODELS
        ]
    )
    mz = pd.DataFrame(
        [
            {
                "series": s,
                "model": m,
                "horizon": h,
                "intercept": 0.0,
                "slope": 1.0,
                "p_value": g.uniform(),
                "r2": 0.1,
            }
            for s in S
            for m in MODELS
            for h in d.HORIZONS
        ]
    )
    sub = pd.DataFrame(
        [
            {
                "series": s,
                "split": "era",
                "group": grp,
                "model": m,
                "mean_qlike": g.normal(),
                "n": 1000,
            }
            for s in S
            for grp in ("before 2008", "2008 on")
            for m in MODELS
        ]
    )
    sample = pd.DataFrame(
        [
            {
                "series": s,
                "first_origin": "1990-01-02",
                "last_origin": "2026-11-01",
                "n_origins": 9000,
            }
            for s in S
        ]
    )
    roll = pd.DataFrame(
        [{"series": s, "model": m, "mean_qlike": -9 + g.normal(0, 0.01)} for s in S for m in MODELS]
    )
    strategies = ["buy and hold", *MODELS, "EWMA-20d (Harvey)"]
    vt = pd.DataFrame(
        [
            {
                "series": s,
                "strategy": st,
                "cost_mult": c,
                "sharpe": g.normal(0.3, 0.1),
                "ann_vol": 0.1,
                "vol_of_vol": g.uniform(0.2, 0.6),
                "skew": 0.0,
                "max_dd_matched": 0.2,
                "worst_1pct_matched": -0.015,
                "turnover": 0.02,
                "avg_leverage": 1.0,
                "at_cap": 0.0,
            }
            for s in S
            for st in strategies
            for c in d.COST_MULTIPLIERS
        ]
    )
    tests = pd.DataFrame(
        [
            {
                "series": s,
                "test": t,
                "diff": g.normal(0, 0.1),
                "p_value": g.uniform(),
                "ci_low": -0.2,
                "ci_high": 0.2,
            }
            for s in S
            for t in ("H4 sharpe", "H5 vol of vol", "H5 worst 1% (matched)", "X Harvey sharpe")
        ]
    )
    failed = pd.DataFrame(
        [
            {"series": s, "window": w, "model": m, "failed": 0, "refits": 500}
            for w in ("expanding", "expanding_boundary")
            for s in S
            for m in MODELS
        ]
    )
    return {
        "mean_loss": mean_loss,
        "dm": dm_df,
        "mcs": mcs,
        "mz": mz,
        "subperiod": sub,
        "sample": sample,
        "rolling10y": roll,
        "vt_metrics": vt,
        "vt_tests": p11r.vt_holm(tests),
        "failed_refits": failed,
        "rank_link": pd.DataFrame({"series": S, "spearman_low_qlike_high_sharpe": 0.1}),
        "sens_mcs": mcs,
        "sens_dm": dm_df,
        "sens_vt_tests": p11r.vt_holm(tests),
    }


def test_holm_is_applied_only_within_registered_families() -> None:
    dm = _fake()["dm"]
    assert dm.loc[dm["test"].str.startswith("X22"), "p_holm"].isna().all()
    h2 = dm[dm["test"] == "H2-QLIKE"]
    assert len(h2) == 128 and (h2["p_holm"] >= h2["p_value"] - 1e-12).all()


def test_report_tables_have_one_row_per_series_or_model() -> None:
    r = _fake()
    assert list(rep.h1_table(r).index) == list(d.SERIES)
    h2 = rep.h2_table(r)
    assert len(h2) == 8 and BENCH not in h2.index
    assert (h2.sum(axis=1) <= 32).all()
    vt = rep.vt_table(r)
    assert len(vt) == 16 and "Holm p" in vt.columns


def test_report_text_is_fully_generated() -> None:
    r = _fake()
    for text in (rep._h_notes(r), rep._vt_notes(r), rep._exploratory(r)):
        assert "nan" not in text.lower() and "{" not in text


def _h4(diffs: list[float], p_holm: list[float]) -> pd.DataFrame:
    names = [f"S{i}" for i in range(len(diffs))]
    return pd.DataFrame({"series": names, "diff": diffs, "p_holm": p_holm})


def test_h4_sentence_names_the_direction_of_the_significant_changes() -> None:
    # the real-data pattern: three significant falls, two positive differences, neither significant
    t = rep.sharpe_change_text(_h4([-0.3, -0.2, -0.25, 0.03, 0.08], [0.01, 0.03, 0.01, 1, 1]))
    assert "in 3 of 5 series, and all 3 are falls (S0, S1, S2)" in t
    assert "positive in 2, none of them significant" in t
    mixed = rep.sharpe_change_text(_h4([0.2, -0.2, -0.1, 0.1], [0.01, 0.02, 0.01, 0.5]))
    assert "they are 1 rise (S0) and 2 falls (S1, S2)" in mixed
    assert "positive in 2, 1 of them significant" in mixed
    one = rep.sharpe_change_text(_h4([0.2, -0.1], [0.01, 0.9]))
    assert "in 1 of 2 series, and it is a rise (S0)" in one and "positive in 1, significant" in one
    none = rep.sharpe_change_text(_h4([-0.1, -0.2], [0.5, 0.9]))
    assert "in none of the 2 series" in none and "positive in none" in none


def test_h2_sentence_counts_comparisons_not_models() -> None:
    text = rep._h_notes(_fake())
    assert "of the 128 model and series comparisons" in text
    assert "(8 models times 16 series)" in text


def test_deviation_checks_flag_failed_refits_and_time_at_the_cap() -> None:
    r = _fake()
    assert rep.deviation_checks(r) == []
    r["failed_refits"].loc[0, "failed"] = 40  # 8% of 500
    m = r["vt_metrics"]
    m.loc[
        (m["strategy"] == TARGET_MODEL) & (m["cost_mult"] == 1.0) & (m["series"] == "UST2Y"),
        "at_cap",
    ] = 0.2
    found = rep.deviation_checks(r)
    assert len(found) == 2 and "40 of 500" in found[0] and "UST2Y" in found[1]


def test_sensitivity_table_compares_registered_and_boundary_counts() -> None:
    r = _fake()
    tab = rep.sensitivity_table(r)
    assert (tab["as registered"] == tab["boundary fits accepted"]).all()
    assert "No count changes." in rep._sensitivity_text(r)
    flipped = r["sens_vt_tests"].copy()
    flipped["diff"] = -flipped["diff"]
    r["sens_vt_tests"] = flipped
    assert "counts change" in rep._sensitivity_text(r)
