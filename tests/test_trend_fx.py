"""Pillar 7 step 3 machinery on known answers (ADR-0006): the pooled Fama regression with
Driscoll-Kraay errors, the Newey-West mean test, monthly returns between fills, the
pre-registered top-3 / bottom-3 rule, and the carry strategy's timing in the backtest engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from quant_research.backtest import weights_engine
from quant_research.backtest.config import BacktestConfig, CostModel
from quant_research.backtest.market import Market
from quant_research.errors import InvalidParameterError, MissingValuesError
from quant_research.trend.calendar import month_ends
from quant_research.trend.carry import forward_premium
from quant_research.trend.evaluate import mean_test, nw_lags, period_excess_returns
from quant_research.trend.fama import next_changes, pooled_fama
from quant_research.trend.portfolios import top_bottom_weights
from quant_research.trend.simulate import CarrySpec, simulate_carry
from quant_research.trend.strategies import CarryPortfolio


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def carry_panel(slope: float, seed: int, months: int = 600) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = simulate_carry(CarrySpec(slope=slope, months=months), rng(seed))
    fp = forward_premium(path.differentials, path.year_fraction)
    return next_changes(path.log_price), fp


def test_nw_lag_rule() -> None:
    assert [nw_lags(n) for n in (1, 50, 100, 300, 600)] == [1, 3, 4, 5, 5]
    with pytest.raises(InvalidParameterError):
        nw_lags(0)


def test_pooled_slope_on_one_currency_equals_newey_west_ols() -> None:
    # With one currency and no cross-section, Driscoll-Kraay is plain Newey-West.
    dq, fp = carry_panel(-1.0, seed=1)
    one_dq, one_fp = dq[["C0"]], fp[["C0"]]
    pooled = pooled_fama(one_dq, one_fp, hac_lags=5)
    data = pd.concat([one_dq["C0"].rename("y"), one_fp["C0"].rename("x")], axis=1).dropna()
    ols = sm.OLS(data["y"], sm.add_constant(data["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    assert pooled.slope == pytest.approx(float(ols.params["x"]), abs=1e-12)
    assert pooled.stderr == pytest.approx(float(ols.bse["x"]), rel=1e-9)


@pytest.mark.parametrize("slope", [-1.0, 0.0, 1.0])
def test_pooled_slope_recovers_the_true_value(slope: float) -> None:
    dq, fp = carry_panel(slope, seed=2)
    res = pooled_fama(dq, fp, hac_lags=nw_lags(len(dq)))
    assert abs(res.slope - slope) < 3 * res.stderr
    assert res.n_obs == 9 * (len(dq) - 1)


def test_driscoll_kraay_test_has_close_to_its_nominal_size() -> None:
    # Under uncovered interest parity (b = 1) a 5% test should reject about 5% of the time,
    # even with the common dollar shock that makes the currencies' errors correlated.
    reps, rejections = 300, 0
    for s in range(reps):
        dq, fp = carry_panel(1.0, seed=1000 + s, months=360)
        rejections += pooled_fama(dq, fp, hac_lags=nw_lags(360)).p_vs_one < 0.05
    assert 0.02 <= rejections / reps <= 0.10


def test_pooled_fama_rejects_bad_input() -> None:
    dq, fp = carry_panel(0.0, seed=3)
    with pytest.raises(InvalidParameterError):
        pooled_fama(dq, fp, hac_lags=-1)
    with pytest.raises(MissingValuesError):
        pooled_fama(dq.iloc[:3], fp.iloc[:3], hac_lags=1)


def test_mean_test_on_iid_returns() -> None:
    x = pd.Series(rng(4).normal(0.01, 0.02, 2000))
    res = mean_test(x)
    assert res.mean == pytest.approx(float(x.mean()), abs=1e-12)
    assert abs(res.mean - 0.01) < 3 * res.stderr
    assert res.stderr == pytest.approx(0.02 / np.sqrt(2000), rel=0.15)
    with pytest.raises(MissingValuesError):
        mean_test(x.iloc[:10])


def test_monthly_excess_returns_between_fills() -> None:
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    nav = pd.Series(np.exp(0.001 * np.arange(len(dates))), index=dates)
    cash = pd.Series(np.r_[1.0, np.full(len(dates) - 1, np.exp(0.0004))], index=dates)
    dec = month_ends(pd.DatetimeIndex(dates))
    out = period_excess_returns(nav, cash, dec)
    # each month runs from the day after one month end to the day after the next; the last
    # decision (the last date) has no fill, so the month before it is not complete
    days = np.diff(dates.get_indexer(dec[:-1]))
    expected = np.expm1(0.001 * days) - np.expm1(0.0004 * days)
    assert len(out) == len(dec) - 2
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-12)


def test_top_bottom_holds_three_each_side_from_six_assets() -> None:
    sig = pd.DataFrame([[1, 2, 3, 4, 5, 6, np.nan, np.nan, np.nan],
                        [1, 2, 3, 4, 5, np.nan, np.nan, np.nan, np.nan]],
                       columns=list("ABCDEFGHI"), dtype=float)  # fmt: skip
    w = top_bottom_weights(sig, k=3, min_assets=6)
    np.testing.assert_allclose(w.iloc[0, :6], [-1 / 3] * 3 + [1 / 3] * 3)
    assert (w.iloc[1] == 0).all()  # only five assets: flat
    with pytest.raises(InvalidParameterError):
        top_bottom_weights(sig, k=3, min_assets=5)


def fx_test_market(jump: pd.Timestamp) -> tuple[Market, dict[str, pd.Series]]:
    """Nine currencies with flat prices and constant rates, except C0's monthly rate, which
    jumps from the lowest to the highest at ``jump``. C8 lists a year late."""
    dates = pd.bdate_range("2001-01-01", "2003-12-31")
    cols = [f"C{i}" for i in range(9)]
    px = pd.DataFrame(1.0, index=dates, columns=cols)
    px.loc[:"2001-12-31", "C8"] = np.nan
    rate = pd.DataFrame({c: float(i + 1) for i, c in enumerate(cols)}, index=dates)
    rate["C0"] = np.where(dates >= jump, 20.0, 0.5)
    rate = rate.where(px.notna(), 0.0)
    market = Market(open=px, close=px, asset_class={c: "fx" for c in cols}, asset_rate=rate,
                    asset_day_count={c: 360 for c in cols},
                    cash_rate=pd.Series(2.0, index=dates))  # fmt: skip
    days = pd.date_range(dates[0], dates[-1], freq="D")
    monthly = {c: pd.Series(c == "C0", index=days) for c in cols}
    return market, monthly


def test_carry_strategy_uses_last_months_monthly_rate_and_passes_lookahead_check() -> None:
    jump = pd.Timestamp("2002-06-03")
    market, monthly = fx_test_market(jump)
    dec = month_ends(market.dates)
    strat = CarryPortfolio(dec, monthly, "top_bottom")
    w = strat.decision_weights(market)
    # June 2002's average is not known at the end of June: C0 is still the lowest yielder.
    assert w.loc["2002-06-28", "C0"] == pytest.approx(-1 / 3)
    assert w.loc["2002-07-31", "C0"] == pytest.approx(1 / 3)
    # C8 is not listed in 2001, so eight currencies rank; it joins in 2002 as the highest.
    assert w.loc["2001-03-30", "C8"] == 0.0
    assert w.loc["2002-03-29", "C8"] == pytest.approx(1 / 3)
    cfg = BacktestConfig(costs=CostModel(multiplier=0.0), lookahead_checks=30)
    result = weights_engine.run(strat, market, cfg)  # raises LookAheadError on any leak
    assert result.nav.iloc[-1] > result.nav.iloc[0]  # flat prices: positive carry only


def test_dollar_factor_is_long_every_eligible_currency() -> None:
    market, monthly = fx_test_market(pd.Timestamp("2002-06-03"))
    w = CarryPortfolio(month_ends(market.dates), monthly, "dollar").decision_weights(market)
    np.testing.assert_allclose(w.loc["2001-03-30"].sum(), 1.0)
    assert w.loc["2001-03-30", "C8"] == 0.0
    np.testing.assert_allclose(w.loc["2002-03-29"].to_numpy(), np.full(9, 1 / 9))
