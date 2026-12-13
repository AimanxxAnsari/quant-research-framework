"""Pillar 7 step 4 machinery on known answers (ADR-0006): curve interpolation with missing
points, duration-neutral weights, eligibility, and the bond carry strategy's timing in the
backtest engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.backtest import weights_engine
from quant_research.backtest.config import BacktestConfig, CostModel
from quant_research.backtest.market import Market
from quant_research.trend.bonds import interpolate, par_duration
from quant_research.trend.calendar import month_ends
from quant_research.trend.strategies import BondCarryPortfolio, duration_neutral_weights

MATS = {"B2": 2.0, "B3": 3.0, "B5": 5.0, "B7": 7.0, "B10": 10.0, "B20": 20.0, "B30": 30.0}
CURVE_MATS = [0.25, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]


def test_interpolation_skips_missing_points_and_never_extrapolates() -> None:
    curve = pd.DataFrame([[1.0, 2.0, 4.0], [1.0, np.nan, 4.0], [np.nan, 2.0, 4.0]],
                         columns=[1.0, 2.0, 3.0])  # fmt: skip
    out = interpolate(curve, 1.5)
    assert out.iloc[0] == pytest.approx(1.5)
    assert out.iloc[1] == pytest.approx(1.75)  # straight line from 1y to 3y
    assert np.isnan(out.iloc[2])  # 1.5y is below the shortest point that day


def test_duration_neutral_top_bottom_on_seven_maturities() -> None:
    idx = pd.DatetimeIndex(["2020-01-31"])
    sig = pd.DataFrame([[7, 6, 5, 4, 3, 2, 1]], index=idx, columns=list(MATS), dtype=float)
    dur = pd.DataFrame([[1.9, 2.8, 4.5, 6.2, 8.5, 14.0, 18.0]], index=idx, columns=list(MATS))
    w = duration_neutral_weights(sig, dur, "top_bottom")
    longs, shorts = w.iloc[0] > 0, w.iloc[0] < 0
    assert list(w.columns[longs]) == ["B2", "B3", "B5"]
    assert list(w.columns[shorts]) == ["B10", "B20", "B30"]
    assert w.loc[idx[0], "B7"] == 0.0
    assert float((w.iloc[0] * dur.iloc[0])[longs].sum()) == pytest.approx(1.0)
    assert float((w.iloc[0] * dur.iloc[0]).sum()) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("n", "k"), [(2, 0), (3, 1), (5, 2), (6, 2), (7, 3)])
def test_leg_size_follows_the_number_of_eligible_maturities(n: int, k: int) -> None:
    idx = pd.DatetimeIndex(["2020-01-31"])
    cols = list(MATS)
    sig = pd.DataFrame([[float(i) if i < n else np.nan for i in range(7)]], index=idx,
                       columns=cols)  # fmt: skip
    dur = pd.DataFrame([[1.0] * 7], index=idx, columns=cols)
    for weighting in ("top_bottom", "rank"):
        w = duration_neutral_weights(sig, dur, weighting)  # type: ignore[arg-type]
        if k == 0:
            assert (w == 0).all().all()
    w = duration_neutral_weights(sig, dur, "top_bottom")
    assert int((w.iloc[0] > 0).sum()) == k and int((w.iloc[0] < 0).sum()) == k


def bond_market(curve: pd.DataFrame) -> Market:
    """Seven bond 'ETFs' with flat prices; B20 lists in 2002; fed funds at 1%."""
    dates = pd.DatetimeIndex(curve.index)
    px = pd.DataFrame(100.0, index=dates, columns=list(MATS))
    px.loc[:"2001-12-31", "B20"] = np.nan
    zero = pd.DataFrame(0.0, index=dates, columns=list(MATS))
    return Market(open=px, close=px, asset_class={a: "etf" for a in MATS}, asset_rate=zero,
                  asset_day_count={a: 360 for a in MATS},
                  cash_rate=pd.Series(1.0, index=dates))  # fmt: skip


def steep_front_curve(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Steep up to 5 years, then flat: the front has the most roll-down per unit of
    duration, the flat long end has only its yield over cash."""
    level = {0.25: 1.0, 2.0: 2.5, 3.0: 3.2, 5.0: 4.0, 7.0: 4.0, 10.0: 4.0, 20.0: 4.0, 30.0: 4.0}
    curve = pd.DataFrame({m: level[m] for m in CURVE_MATS}, index=dates)
    curve.loc[:"2000-12-31", 0.25] = np.nan  # no 3-month yield in 2000
    return curve


def test_signal_ranks_the_steep_front_highest_and_respects_eligibility() -> None:
    dates = pd.bdate_range("2000-01-03", "2003-12-31")
    curve = steep_front_curve(dates)
    market = bond_market(curve)
    strat = BondCarryPortfolio(month_ends(market.dates), curve, MATS)
    sig, dur = strat.signals(market)
    # 2000: no 3-month yield, so the 2-year cannot be rolled down; B20 not listed
    assert np.isnan(sig.loc["2000-06-30", "B2"]) and np.isnan(sig.loc["2000-06-30", "B20"])
    assert sig.loc["2003-06-30"].notna().all()
    row = sig.loc["2003-06-30"]
    assert row.idxmax() == "B2"
    # where the curve is flat there is no roll-down: the signal is (y - rf) h / D exactly
    for asset in ("B10", "B20", "B30"):
        n = MATS[asset]
        expected = (0.04 - 0.01) / 12.0 / float(par_duration(0.04, n))
        assert row[asset] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(dur.loc["2003-06-30", "B10"], par_duration(0.04, 10.0))
    w = strat.decision_weights(market)
    assert int((w.loc["2000-06-30"] > 0).sum()) == 2  # five eligible: two a side
    assert int((w.loc["2003-06-30"] > 0).sum()) == 3


def test_bond_carry_strategy_passes_the_engines_lookahead_check() -> None:
    dates = pd.bdate_range("2000-01-03", "2003-12-31")
    rng = np.random.default_rng(7)
    curve = steep_front_curve(dates) + rng.normal(0, 0.05, (len(dates), len(CURVE_MATS)))
    market = bond_market(curve)
    strat = BondCarryPortfolio(month_ends(market.dates), curve, MATS)
    cfg = BacktestConfig(costs=CostModel(multiplier=0.0), lookahead_checks=30)
    weights_engine.run(strat, market, cfg)  # raises LookAheadError on any leak
