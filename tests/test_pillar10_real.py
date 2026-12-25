"""Pillar 10 real-data study machinery on synthetic markets (no warehouse): the 30-year block
and eligibility rules, failure handling, the look-ahead check, the registered tests, the whole
``compute`` pipeline with its report, and the holdout guard."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from quant_research.backtest.config import BacktestConfig, CostModel
from quant_research.backtest.market import Market
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.portfolio.allocators import EqualWeight, InverseVolatility
from quant_research.portfolio.curves import CurveParams, par_yields
from quant_research.portfolio.errors import OptimisationError
from quant_research.portfolio.shortrate import ShortRateParams, cir_simulate
from quant_research.studies import pillar10_holdout as ho
from quant_research.studies import pillar10_real as real
from quant_research.studies import pillar10_real_data as d
from quant_research.studies import pillar10_real_desc as desc
from quant_research.studies import pillar10_real_report as rep
from quant_research.studies import pillar10_real_run as rr
from quant_research.studies.pillar7_fx import CURRENCIES
from quant_research.trend.calendar import month_ends

CONFIG = BacktestConfig(costs=CostModel(bps={"etf": 2.0, "fx": 1.0}), lookahead_checks=3)
LATE = "SEK"


def synthetic_market(start: str = "1995-01-02", end: str = "2011-12-30", seed: int = 0) -> Market:
    """Nine currencies (9% vol, 2% foreign rate) and seven bond indices (1% to 10% vol) on
    business days; SEK starts three years late; USD cash at 1%."""
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    vols = np.r_[np.full(9, 0.09), np.linspace(0.01, 0.10, 7)] / np.sqrt(261)
    drift = np.r_[np.zeros(9), np.linspace(0.005, 0.02, 7) / 261]
    rets = rng.standard_normal((len(dates), 16)) * vols + drift
    px = pd.DataFrame(np.exp(np.cumsum(rets, axis=0)), index=dates, columns=list(d.ASSETS))
    px.loc[: pd.Timestamp(start) + pd.DateOffset(years=3), LATE] = np.nan
    rate = pd.DataFrame(0.0, index=dates, columns=px.columns)
    rate[list(CURRENCIES)] = 2.0
    rate = rate.where(px.notna(), 0.0)
    return Market(open=px, close=px,
                  asset_class={a: "fx" if a in CURRENCIES else "etf" for a in px.columns},
                  asset_rate=rate, asset_day_count={a: 360 for a in px.columns},
                  cash_rate=pd.Series(1.0, index=dates), cash_day_count=360)  # fmt: skip


@pytest.fixture(scope="module")
def market() -> Market:
    return synthetic_market()


# ------------------------------------------------------------------ rules


def test_ust30_block_uses_the_whole_schedule() -> None:
    sched = month_ends(pd.bdate_range("1995-01-02", "2012-12-31"))
    b = d.ust30_blocked(sched)
    assert not b[pd.Timestamp("2001-12-31")]  # holding month ends 2002-01-31, before the gap
    assert b[pd.Timestamp("2002-01-31")]  # its holding month runs into 2002-02-19
    assert b[pd.Timestamp("2010-12-31")]  # lookback reaches back to 2005-12
    assert not b[pd.Timestamp("2011-03-31")]  # lookback starts 2006-03, after the gap
    # cutting the schedule does not change the answer for the decisions that remain
    cut = sched[sched <= pd.Timestamp("2002-01-31")]
    assert d.ust30_blocked(sched).reindex(cut).equals(d.ust30_blocked(sched)[cut])
    # an expanding window never forgets the gap
    assert d.ust30_blocked(sched, None)[pd.Timestamp("2012-12-31")]


def test_eligibility_needs_a_full_window_and_a_price(market: Market) -> None:
    sched = d.registered_decisions(market)
    rets = d.monthly_excess(market, sched)
    ok = d.eligibility(market, sched, rets)
    first_sek = rets[LATE].first_valid_index()
    sek_ok = ok[LATE][ok[LATE]]
    assert sek_ok.index[0] == rets.index[rets.index.get_loc(first_sek) + d.WINDOW - 1]
    assert not ok.loc[pd.Timestamp("2002-01-31"), d.UST30]
    assert ok.loc[pd.Timestamp("2001-12-31"), d.UST30]


@dataclass(frozen=True)
class FailsOnce:
    """1/N, except it raises at one chosen window length (a scripted failure)."""

    fail_rows: int
    name: str = "flaky"

    def weights(self, returns: npt.ArrayLike) -> npt.NDArray[np.float64]:
        x = np.asarray(returns)
        if x.shape[1] == self.fail_rows:
            raise OptimisationError("scripted")
        return np.asarray(InverseVolatility().weights(x))


def test_a_failed_decision_keeps_the_previous_weights_on_live_assets(market: Market) -> None:
    sched = d.registered_decisions(market)
    # 15 eligible assets happen twice: before 2002 (no weights yet, so cash) and once SEK has
    # a full window while the 30-year is blocked (the previous month had 14 assets)
    strat = rr.AllocationPortfolio(FailsOnce(15), sched)
    w = strat.decision_weights(market)
    fails = [pd.Timestamp(f[:10]) for f in strat.failures]
    assert (w.loc[[t for t in fails if t < pd.Timestamp("2002-01-01")]] == 0.0).all().all()
    first_fail = next(t for t in fails if w.loc[w.index[w.index.get_loc(t) - 1]].sum() > 0)
    prev = w.index[w.index.get_loc(first_fail) - 1]
    expected = w.loc[prev] / w.loc[prev].sum()
    np.testing.assert_allclose(w.loc[first_fail].to_numpy(), expected.to_numpy(), atol=1e-12)
    assert w.loc[first_fail, LATE] == 0.0  # newly eligible, but no previous weight to keep


def test_too_few_assets_means_cash(market: Market) -> None:
    sched = d.registered_decisions(market)
    strat = rr.AllocationPortfolio(EqualWeight(), sched, min_assets=17)
    assert (strat.decision_weights(market) == 0.0).all().all()


def test_truncation_before_the_gap_keeps_the_decision(market: Market) -> None:
    sched = d.registered_decisions(market)
    full = rr.AllocationPortfolio(InverseVolatility(), sched).decision_weights(market)
    cut = rr.AllocationPortfolio(InverseVolatility(), sched).decision_weights(
        market.up_to(pd.Timestamp("2002-02-10"))
    )
    t = pd.Timestamp("2002-01-31")
    pd.testing.assert_series_equal(full.loc[t], cut.loc[t])
    assert full.loc[t, d.UST30] == 0.0


# ------------------------------------------------------------------ tests


def test_h1_holm_and_verdicts() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(0.002, 0.02, 300)
    m = pd.DataFrame({"1/N": base, "same": base + rng.normal(0, 0.001, 300),
                      "better": base + 0.004, "worse": base - 0.004},
                     index=pd.date_range("2000-01-31", periods=300, freq="ME"))  # fmt: skip
    h1 = rr.h1_table(m)
    assert (h1["p_holm"] >= h1["p_value"] - 1e-12).all()
    assert h1.loc["better", "verdict"] == "beats 1/N"
    assert h1.loc["worse", "verdict"] == "loses to 1/N"
    assert h1.loc["same", "verdict"] == "not significant"
    h23 = rr.h2_h3(m)
    assert h23["best"] == "better"
    assert 0.0 <= float(h23["pbo"]) <= 1.0


# ------------------------------------------------------------------ pipeline


def synthetic_inputs(market: Market) -> real.Inputs:
    days = pd.bdate_range("2010-01-04", "2011-12-30")
    n = np.array(list(desc.PAR_TENORS.values()))
    rng = np.random.default_rng(2)
    level = 4.0 + np.cumsum(rng.normal(0, 0.03, len(days)))
    curve = pd.DataFrame([par_yields(CurveParams(lv, -1.5, 1.0, -0.5, 1.5, 8.0), n)
                          for lv in level], index=days, columns=list(n))  # fmt: skip
    curve += rng.normal(0, 0.01, curve.shape)
    rates = cir_simulate(ShortRateParams(0.5, 0.04, 0.06), 0.03, 1 / 12, 300,
                         np.random.default_rng(4))  # fmt: skip
    rates[[100, 101, 150]] = 0.0
    short = pd.Series(rates, index=pd.period_range("1980-01", periods=301, freq="M"))
    cal = pd.date_range(market.dates[0], market.dates[-1], freq="D")
    flags = {c: pd.Series(False, index=cal) for c in CURRENCIES}
    sched = d.registered_decisions(market)
    p7 = pd.DataFrame(rng.normal(0, 0.02, (len(sched), 4)), index=sched,
                      columns=list(desc.PILLAR7_SERIES.values()))  # fmt: skip
    return real.Inputs(market, desc.ParCurve(curve, 0), short, flags, p7)


def test_compute_and_report_run_end_to_end(market: Market, tmp_path: Path) -> None:
    folder = tmp_path / "reports" / "pillar10" / "real"
    meta = real.compute(synthetic_inputs(market), CONFIG, folder, {"git_commit": "abc"},
                        workers=2)  # fmt: skip
    assert meta["gsw_comparison"].startswith("skipped")
    assert meta["descriptive"]["short_rate"]["floored_months"] == 3
    h1 = pd.read_csv(folder / "h1.csv", index_col=0)
    assert len(h1) == 7 and int(h1["months"].iloc[0]) > 24
    sens = pd.read_csv(folder / "sensitivities.csv", index_col=0)
    assert set(sens["variant"]) == set(real.sensitivity_sets())
    text = rep.block(tmp_path)
    assert "nan" not in text.lower().replace("nan)", "")
    for line in text.splitlines():
        if "$" not in line and "<picture>" not in line:
            assert "{" not in line and "}" not in line, line
    for fig in (rep.FIG_WEALTH, rep.FIG_SHARPE, rep.FIG_CURVE):
        assert (tmp_path / fig).exists()
        assert (tmp_path / fig.replace(".png", "-dark.png")).exists()
    # resuming after a stop keeps the headline files byte for byte and redoes the rest
    before = {p.name: p.read_bytes() for p in folder.glob("*.csv")}
    (folder / "exposures.csv").unlink()
    meta2 = real.compute(synthetic_inputs(market), CONFIG, folder, {"git_commit": "def"},
                         workers=2, reuse_headline=True)  # fmt: skip
    assert meta2["headline_reused"] is True
    for name in ("h1.csv", "monthly_x1.csv", "sensitivities.csv", "positions.csv"):
        assert (folder / name).read_bytes() == before[name]
    assert (folder / "exposures.csv").read_bytes() == before["exposures.csv"]


# ------------------------------------------------------------------ holdout


def _repo(tmp_path: Path, frozen: bool) -> Settings:
    root = tmp_path / "repo"
    folder = root / "reports" / "pillar10" / "real"
    folder.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (folder / ho.FROZEN).write_text(
        '{"not_before": "2029-01-01", "opened_tag": "x-opened", '
        '"methods": [], "first_decision_on_or_after": "2027-01-01"}'
    )
    if frozen:
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    return Settings(root=root, data_dir=root, config_dir=root)


def test_holdout_refuses_until_frozen_and_due(tmp_path: Path) -> None:
    s = _repo(tmp_path, frozen=False)
    with pytest.raises(ConfigError, match="frozen"):
        ho.guard(s, pd.Timestamp("2030-01-01"))
    subprocess.run(["git", "-C", str(s.root), "add", "."], check=True)
    with pytest.raises(ConfigError, match="before 2029-01-01"):
        ho.guard(s, pd.Timestamp("2028-12-31"))
    assert ho.guard(s, pd.Timestamp("2029-01-01"))["not_before"] == "2029-01-01"
    ho.holdout_dir(s).mkdir(parents=True)
    with pytest.raises(ConfigError, match="only once"):
        ho.guard(s, pd.Timestamp("2029-06-01"))


def test_holdout_table_compares_signs() -> None:
    idx = pd.date_range("2026-01-31", periods=30, freq="ME")
    rng = np.random.default_rng(0)
    base = rng.normal(0.001, 0.01, 30)
    m = pd.DataFrame({"1/N": base, "a": base + 0.002, "b": base - 0.002}, index=idx)
    h1 = pd.DataFrame({"difference": [0.1, 0.1]}, index=["a", "b"])
    t = ho.holdout_table(m, h1, pd.Timestamp("2027-01-01"))
    assert int(t["months"].iloc[0]) == len(idx[idx >= "2027-01-01"])
    assert bool(t.loc["a", "sign_matches"]) and not bool(t.loc["b", "sign_matches"])


def test_config_is_not_mutated() -> None:
    assert replace(CONFIG).lookahead_checks == 3
