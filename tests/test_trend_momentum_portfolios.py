"""Pillar 7 step 5 machinery on known answers (ADR-0006): the excess-return index, the
cross-sectional momentum ranking and its skip month, the trend portfolio on markets with and
without trends, and the leverage cap, all through the backtest engine's look-ahead check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.backtest import weights_engine
from quant_research.backtest.config import BacktestConfig, CostModel
from quant_research.backtest.market import Market
from quant_research.trend.calendar import month_ends
from quant_research.trend.simulate import TrendSpec, simulate_trend
from quant_research.trend.strategies import MomentumPortfolio, TrendPortfolio, excess_log_index

NO_COSTS = BacktestConfig(costs=CostModel(multiplier=0.0), lookahead_checks=25)
# known-answer runs without the cap: the engine's own limit must not bind either
UNCAPPED = BacktestConfig(costs=CostModel(multiplier=0.0), lookahead_checks=25,
                          max_gross_leverage=50.0)  # fmt: skip


def market_from(prices: pd.DataFrame, asset_class: str = "etf", rate: float = 0.0,
                cash: float = 2.0) -> Market:  # fmt: skip
    rates = pd.DataFrame(rate if asset_class == "fx" else 0.0, index=prices.index,
                         columns=prices.columns).where(prices.notna(), 0.0)  # fmt: skip
    cols = list(prices.columns)
    return Market(open=prices, close=prices, asset_class={c: asset_class for c in cols},
                  asset_rate=rates, asset_day_count={c: 360 for c in cols},
                  cash_rate=pd.Series(cash, index=prices.index))  # fmt: skip


def test_excess_index_is_own_interest_over_cash_for_a_flat_price() -> None:
    dates = pd.bdate_range("2020-01-01", "2020-03-31")
    m = market_from(pd.DataFrame({"X": 1.0}, index=dates), asset_class="fx", rate=5.0, cash=2.0)
    idx = excess_log_index(m)["X"]
    days = (dates - dates[0]).days.to_numpy()
    gaps = np.diff(np.r_[0, days])
    expected = np.cumsum(np.log1p(0.05 * gaps / 360) - np.log1p(0.02 * gaps / 360))
    np.testing.assert_allclose(idx.to_numpy(), expected, rtol=1e-12, atol=1e-15)


def drift_prices(drifts: list[float], dates: pd.DatetimeIndex) -> pd.DataFrame:
    t = np.arange(len(dates))[:, None]
    return pd.DataFrame(np.exp(np.asarray(drifts)[None, :] * t), index=dates,
                        columns=[f"C{i}" for i in range(len(drifts))])  # fmt: skip


def test_momentum_ranks_on_past_returns_and_skips_the_last_month() -> None:
    dates = pd.bdate_range("2000-01-03", "2003-12-31")
    px = drift_prices([-3e-4, -2e-4, -1e-4, 0.0, 1e-4, 2e-4, 3e-4, 4e-4, 5e-4], dates)
    # C0 jumps 50% in the last week of June 2002: the skip version ignores it for a month
    px.loc["2002-06-24":, "C0"] *= 1.5
    m = market_from(px)
    dec = month_ends(m.dates)
    skip = MomentumPortfolio(dec).decision_weights(m)
    noskip = MomentumPortfolio(dec, months=12, skip=0).decision_weights(m)
    assert list(skip.columns[skip.loc["2001-06-29"] > 0]) == ["C6", "C7", "C8"]
    assert skip.loc["2002-06-28", "C0"] == pytest.approx(-1 / 3)  # jump not seen yet
    assert noskip.loc["2002-06-28", "C0"] > 0  # the no-skip version sees it at once
    assert (skip.loc[:"2000-12-29"] == 0).all().all()  # no full lookback in the first year
    weights_engine.run(MomentumPortfolio(dec), m, NO_COSTS)  # look-ahead check


def test_trend_earns_with_persistent_trends_and_hits_its_volatility_scale() -> None:
    sim = simulate_trend(TrendSpec(n_assets=8, days=261 * 20, drift_sd=0.10, half_life=500.0),
                         np.random.default_rng(3))  # fmt: skip
    px = (1.0 + sim).cumprod()
    m = market_from(px, cash=0.0)
    strat = TrendPortfolio(month_ends(m.dates), max_gross=50.0)
    nav = weights_engine.run(strat, m, UNCAPPED).nav
    assert nav.iloc[-1] > nav.iloc[0]
    # each position aims at 40% / N of volatility: with vol 10%, |w| about 0.4 / (8 x 0.1)
    w = strat.decision_weights(m).iloc[24:]
    assert float(w.abs().mean().mean()) == pytest.approx(0.5, rel=0.25)


def test_trend_without_trends_earns_nothing_on_average() -> None:
    results = []
    for seed in range(8):
        sim = simulate_trend(TrendSpec(n_assets=8, days=261 * 15, drift_sd=0.0),
                             np.random.default_rng(100 + seed))  # fmt: skip
        m = market_from((1.0 + sim).cumprod(), cash=0.0)
        cfg = BacktestConfig(costs=CostModel(multiplier=0.0), lookahead_checks=0,
                             max_gross_leverage=50.0)  # fmt: skip
        nav = weights_engine.run(TrendPortfolio(month_ends(m.dates), max_gross=50.0), m, cfg).nav
        years = len(nav) / 261
        results.append(np.log(nav.iloc[-1] / nav.iloc[0]) / years)
    assert abs(float(np.mean(results))) < 3 * float(np.std(results)) / np.sqrt(len(results))


def test_leverage_cap_scales_the_whole_portfolio_to_the_limit() -> None:
    dates = pd.bdate_range("2000-01-03", "2002-12-31")
    rng = np.random.default_rng(5)
    r = rng.normal(2e-5, 1e-4, (len(dates), 4))  # about 0.16% a year: weights explode
    m = market_from(pd.DataFrame(np.exp(np.cumsum(r, axis=0)), index=dates,
                                 columns=list("ABCD")))  # fmt: skip
    strat = TrendPortfolio(month_ends(m.dates))
    assert strat.capped_decisions(m) > 0
    gross = strat.decision_weights(m).abs().sum(axis=1)
    assert float(gross.max()) == pytest.approx(4.0, rel=1e-12)
    weights_engine.run(strat, m, NO_COSTS)  # the engine's leverage limit is not hit


def test_always_long_keeps_the_sizes_and_drops_the_signs() -> None:
    sim = simulate_trend(TrendSpec(n_assets=6, days=261 * 6, drift_sd=0.1),
                         np.random.default_rng(9))  # fmt: skip
    m = market_from((1.0 + sim).cumprod(), cash=0.0)
    dec = month_ends(m.dates)
    trend = TrendPortfolio(dec, max_gross=50.0).decision_weights(m)
    long = TrendPortfolio(dec, max_gross=50.0, always_long=True).decision_weights(m)
    np.testing.assert_allclose(long.to_numpy(), trend.abs().to_numpy(), atol=1e-15)
