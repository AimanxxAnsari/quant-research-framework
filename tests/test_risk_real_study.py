"""Pillar 9.5 plumbing on simulated data: books, the trend-book guard, and the whole study
run end to end on a stand-in (no warehouse, no real data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import ConfigError, EmptySeriesError, MisalignedDataError
from quant_research.risk.portfolio import book_returns
from quant_research.studies import pillar9_real as study
from quant_research.studies import pillar9_real_data as d
from quant_research.studies import pillar9_real_report as report
from quant_research.studies import pillar9_real_run as run


def _series(days: pd.DatetimeIndex, seed: int) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0, 0.01, len(days)), index=days)


def test_common_panel_sums_returns_across_missing_days() -> None:
    days = pd.bdate_range("2020-01-01", periods=1000)
    a = _series(days, 1)
    b = _series(days, 2).drop(days[[10, 11, 500]])
    panel = d.common_panel({"a": a, "b": b})
    assert days[10] not in panel.index and days[11] not in panel.index
    # a's return on day 12 spans days 10 to 12 because b had no price on 10 and 11
    assert panel.loc[days[12], "a"] == pytest.approx(a.iloc[10:13].sum())
    assert panel.loc[days[12], "b"] == pytest.approx(b.loc[days[12]])
    np.testing.assert_allclose(panel["a"].sum(), a.iloc[1:].sum())


def test_erc_book_has_no_look_ahead_and_matches_by_hand() -> None:
    days = pd.bdate_range("2015-01-01", periods=1400)
    panel = pd.DataFrame({k: _series(days, i) * (i + 1) for i, k in enumerate("abc")})
    book, w = d.erc_book(panel)
    first = int(np.flatnonzero(panel.index == w.index[0])[0])
    assert first >= d.ERC_WINDOW and w.index[0].day <= 7
    # changing returns after a refit date leaves that refit's weights unchanged
    later = panel.copy()
    later.iloc[first + 30 :] *= 5.0
    _, w2 = d.erc_book(later)
    np.testing.assert_allclose(w.iloc[0], w2.iloc[0], rtol=1e-12)
    # the first month of the book uses the first weights as fixed fractions
    n = int(np.flatnonzero(panel.index == w.index[1])[0]) - first
    by_hand = book_returns(panel.iloc[first : first + n].to_numpy(), w.iloc[0].to_numpy())
    np.testing.assert_allclose(book.iloc[:n].to_numpy(), by_hand, rtol=1e-12)
    # equal risk: higher-volatility series get smaller weights
    assert w.iloc[0]["a"] > w.iloc[0]["b"] > w.iloc[0]["c"]


def test_excess_returns_subtract_cash_and_start_after_the_first_fill() -> None:
    days = pd.bdate_range("2020-01-01", periods=6)
    nav = pd.Series([1.0, 1.0, 1.01, 1.0302, 1.0302, 1.04], index=days)
    cash = pd.Series([1.0, 1.0001] * 3, index=days)
    out = d.excess_log_returns(nav, cash, days[1])
    assert list(out.index) == list(days[2:])
    assert out.iloc[0] == pytest.approx(np.log(1.01))  # cash growth on that day is 1
    assert out.iloc[1] == pytest.approx(np.log(1.0302 / 1.01) - np.log(1.0001))
    with pytest.raises(MisalignedDataError):
        d.excess_log_returns(nav, cash.iloc[1:], days[1])
    with pytest.raises(EmptySeriesError):
        d.excess_log_returns(nav, cash, days[-1])


def test_trend_book_guard_refuses_pillar7_holdout() -> None:
    ok = pd.DatetimeIndex(["2026-10-30", "2026-11-30"])
    d.check_before_holdout(ok, pd.bdate_range("2026-11-01", "2026-12-31"))
    with pytest.raises(ConfigError):
        d.check_before_holdout(pd.DatetimeIndex(["2026-12-31"]), ok)
    with pytest.raises(ConfigError):
        d.check_before_holdout(ok, pd.bdate_range("2026-12-01", "2027-01-05"))


def test_scoring_mask_drops_the_constructed_30y_window_for_its_holders() -> None:
    days = pd.bdate_range("2001-01-01", "2007-01-01")
    for label in ("UST30Y", d.ERC, d.TREND):
        m = d.scoring_mask(label, days)
        inside = (days >= "2002-02-19") & (days <= "2006-02-08")
        assert not m[inside].any() and m[~inside].all()
    assert d.scoring_mask("UST10Y", days).all()


def test_law_blocks_follow_the_evaluation_rows() -> None:
    from quant_research.risk.measures import GarchParametric
    from quant_research.vol.simulate import GarchSpec, simulate_garch

    spec = GarchSpec(kind="garch", omega=2e-6, alpha=0.08, beta=0.9, nu=6.0)
    x, _ = simulate_garch(spec, 1300, np.random.default_rng(3))
    fc, laws = GarchParametric().forecast_with_laws(x, 1000)
    rows = np.r_[0:40, 70:300]  # a masked stretch in the middle
    blocks = run.law_blocks("GARCH-t", run.MethodRun(fc, laws), rows)
    assert blocks[0].lo == 0 and blocks[-1].hi == rows.size
    assert all(a.hi == b.lo for a, b in zip(blocks[:-1], blocks[1:], strict=True))


def test_whole_study_runs_end_to_end_on_simulated_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # three portfolios and small simulation counts keep this quick; the full-size dry run on
    # all 18 is done by hand before the real run (see the devlog)
    for name, value in (("DQ_SIMS", 200), ("Z2_SIMS", 200), ("TEN_DAY_SIMS", 2000),
                        ("COPULA_SIMS", 20_000)):  # fmt: skip
        monkeypatch.setattr(d, name, value)
    monkeypatch.setattr(d, "PORTFOLIOS", ("GBP", "UST30Y", d.ERC))
    data = d.simulated_data(seed=4, first_year=2018)
    res = study.execute(data, tmp_path, tmp_path / "f.parquet", {"test": True},
                        runs=("registered",), workers=1)  # fmt: skip
    reg = res["coverage"]
    assert len(reg) == 15 and reg["cc_p_holm"].notna().all()
    assert (reg["cc_p_holm"] >= reg["cc_p"] - 1e-12).all()
    assert res["fz0"]["p_value_holm"].notna().sum() == 12
    assert (tmp_path / "f.parquet").exists() and (tmp_path / "manifest.json").exists()
    text = report.block_real(tmp_path, tmp_path)
    assert "H1" in text and "H4" in text and "\u2014" not in text
    report.figures(tmp_path, study.load(tmp_path))
    assert (tmp_path / report.FIG_BREACH).exists()


def test_portfolio_job_survives_failed_refits(monkeypatch: pytest.MonkeyPatch) -> None:
    """About 40% of refits fail, including the first two blocks: evaluation starts after the
    first good fit, the laws still tile, the 10-day step finds every fit, failures are counted."""
    from quant_research.vol.base import VolatilityEstimationError
    from quant_research.vol.garch import Garch

    original = Garch.fit

    def flaky(self: Garch, returns: np.ndarray) -> object:
        block = (len(returns) - d.MIN_TRAIN) // 21
        if block < 2 or block % 5 in (1, 3):
            raise VolatilityEstimationError("simulated failure")
        return original(self, returns)

    monkeypatch.setattr(Garch, "fit", flaky)
    for name, value in (("DQ_SIMS", 200), ("Z2_SIMS", 200), ("TEN_DAY_SIMS", 2000)):
        monkeypatch.setattr(d, name, value)
    data = d.simulated_data(seed=6, first_year=2019)
    out = run.portfolio_job(run.Task("GBP", 1, data.returns["GBP"], ("registered",)))
    cov = out["coverage"].set_index("method")
    g = cov.loc["GARCH-t"]
    assert g["failed_refits"] / g["refits"] > 0.3
    first = pd.Timestamp(str(cov.loc["HS-250", "first"]))
    assert first >= data.returns["GBP"].index[d.MIN_TRAIN + 42]
    assert (cov["days"] == cov["days"].iloc[0]).all()
    td = out["ten_day"]
    assert set(td[td["kind"] == "simulated"]["method"]) == set(run.GARCH_METHODS)


def test_a_failed_job_saves_the_rest_and_exits_non_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    for name, value in (("DQ_SIMS", 200), ("Z2_SIMS", 200), ("TEN_DAY_SIMS", 2000),
                        ("COPULA_SIMS", 20_000)):  # fmt: skip
        monkeypatch.setattr(d, name, value)
    monkeypatch.setattr(d, "PORTFOLIOS", ("GBP", "UST10Y"))
    real_job = study.portfolio_job

    def broken(task: run.Task) -> dict[str, pd.DataFrame]:
        if task.name == "UST10Y":
            raise RuntimeError("boom")
        return real_job(task)

    monkeypatch.setattr(study, "portfolio_job", broken)
    data = d.simulated_data(seed=7, first_year=2019)
    with pytest.raises(study.IncompleteRunError):
        study.execute(data, tmp_path, tmp_path / "f.parquet", {}, runs=("registered",),
                      workers=1)  # fmt: skip
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["complete"] is False and "UST10Y" in man["failed_jobs"]
    cov = pd.read_csv(tmp_path / "coverage.csv")
    assert set(cov["portfolio"]) == {"GBP"} and "cc_p_holm" not in cov
    assert (tmp_path / "staging" / "GBP" / "coverage.parquet").exists()
