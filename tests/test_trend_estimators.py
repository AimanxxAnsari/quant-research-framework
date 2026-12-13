"""Pillar 7 estimators on simulated markets with known answers (ADR-0006): the Fama slope, the
carry premium of tercile portfolios, momentum with and without persistent trends, volatility
scaling, and bond carry and roll-down on a curve that does not move."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.trend.bonds import (
    bond_price,
    carry_rolldown,
    interpolate,
    par_duration,
)
from quant_research.trend.calendar import month_ends
from quant_research.trend.carry import forward_premium
from quant_research.trend.fama import fama_regression, next_changes
from quant_research.trend.momentum import ewma_vol, trailing_returns, tsmom_weights
from quant_research.trend.portfolios import tercile_weights
from quant_research.trend.simulate import (
    CarrySpec,
    TrendSpec,
    simulate_carry,
    simulate_trend,
    static_zero_curve,
)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def log_index(r: pd.DataFrame) -> pd.DataFrame:
    """Daily log total-return index from simple returns."""
    return pd.DataFrame(np.log1p(r.to_numpy()), index=r.index, columns=r.columns).cumsum()


def t_stat(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(len(x)))


# ------------------------------------------------------------------ carry and Fama


@pytest.mark.parametrize("slope", [-1.0, 0.0, 1.0])
def test_fama_recovers_the_known_slope(slope: float) -> None:
    path = simulate_carry(CarrySpec(slope=slope, months=1200), rng(1))
    fp = forward_premium(path.differentials, path.year_fraction)
    dq = next_changes(path.log_price)
    for c in ("C0", "C8"):
        res = fama_regression(dq[c], fp[c], hac_lags=3)
        assert abs(res.slope - slope) < 3 * res.stderr + 0.05
    res = fama_regression(dq["C0"], fp["C0"], hac_lags=3)
    assert (res.p_vs_one > 0.01) == (slope == 1.0) or slope != 1.0


def test_uip_is_rejected_when_the_slope_is_zero() -> None:
    path = simulate_carry(CarrySpec(slope=0.0, months=1200, diff_sd=1.0), rng(2))
    fp = forward_premium(path.differentials, path.year_fraction)
    res = fama_regression(next_changes(path.log_price)["C4"], fp["C4"], hac_lags=3)
    assert res.p_vs_one < 0.01 and res.n == 1199


def test_tercile_carry_earns_the_known_premium() -> None:
    for slope in (0.0, 1.0):
        path = simulate_carry(CarrySpec(slope=slope), rng(3))
        d, tau = path.differentials, path.year_fraction
        w = tercile_weights(d)
        rx = next_changes(path.log_price).add(d.mul(tau, axis=0) / 100.0)
        realised = (w * rx).sum(axis=1).iloc[:-1]
        expected = ((1 - slope) * (w * d).sum(axis=1) * tau / 100.0).iloc[:-1]
        se = realised.sub(expected).std() / np.sqrt(len(realised))
        assert abs(realised.mean() - expected.mean()) < 4 * se
    assert expected.abs().max() == 0.0  # slope 1: uncovered parity leaves no premium


def test_fama_input_checks() -> None:
    s = pd.Series(np.arange(10.0))
    with pytest.raises(MissingValuesError):
        fama_regression(s, s, hac_lags=1)
    with pytest.raises(MisalignedDataError):
        fama_regression(s, s.iloc[:5], hac_lags=1)
    with pytest.raises(InvalidParameterError):
        fama_regression(s, s, hac_lags=-1)


# ------------------------------------------------------------------ momentum


def _momentum_t_stats(drift_sd: float, seed: int = 0) -> tuple[float, float]:
    r = simulate_trend(TrendSpec(drift_sd=drift_sd, half_life=500), rng(seed))
    idx = log_index(r)
    dec = month_ends(pd.DatetimeIndex(r.index))
    trailing = trailing_returns(idx, dec, 12)
    vol = ewma_vol(r).reindex(dec)
    nxt = np.exp(idx.reindex(dec).diff().shift(-1)) - 1
    ts = (tsmom_weights(trailing, vol) * nxt).sum(axis=1).iloc[13:-1]
    xs = (tercile_weights(trailing) * nxt).sum(axis=1).iloc[13:-1]
    return t_stat(ts), t_stat(xs)


def test_momentum_finds_trends_only_when_they_exist() -> None:
    ts0, xs0 = _momentum_t_stats(0.0)
    assert abs(ts0) < 3 and abs(xs0) < 3
    ts1, xs1 = _momentum_t_stats(0.10)
    assert ts1 > 4 and xs1 > 4


def test_volatility_scaling_hits_its_target() -> None:
    r = simulate_trend(TrendSpec(n_assets=1, vol=0.15), rng(5))
    vol = ewma_vol(r)
    w = (0.40 / vol).shift(1)  # decided at yesterday's close
    realised = (w * r).dropna().std().iloc[0] * np.sqrt(261)
    assert realised == pytest.approx(0.40, rel=0.05)


def test_trailing_returns_have_no_look_ahead() -> None:
    r = simulate_trend(TrendSpec(n_assets=3, days=2000), rng(6))
    idx = log_index(r)
    dec = month_ends(pd.DatetimeIndex(r.index))
    full = trailing_returns(idx, dec, 6, skip=1)
    for d in dec[20::15]:
        cut = trailing_returns(idx.loc[:d], dec[dec <= d], 6, skip=1)
        np.testing.assert_array_equal(cut.loc[d].to_numpy(), full.loc[d].to_numpy())
    vol_full = ewma_vol(r)
    d = r.index[1500]
    pd.testing.assert_series_equal(ewma_vol(r.loc[:d]).loc[d], vol_full.loc[d])


def test_momentum_input_checks() -> None:
    idx = pd.DataFrame({"A": np.arange(5.0)}, index=pd.bdate_range("2020-01-01", periods=5))
    with pytest.raises(InvalidParameterError):
        trailing_returns(idx, pd.DatetimeIndex(idx.index[-1:]), 0)
    with pytest.raises(InvalidParameterError):
        tsmom_weights(idx, idx * 0.0)
    with pytest.raises(InvalidParameterError):
        ewma_vol(idx, com=0.0)


# ------------------------------------------------------------------ bonds


def test_carry_and_rolldown_is_the_whole_return_of_a_zero_on_a_static_curve() -> None:
    mats = (0.25, 1.0, 2.0, 5.0, 10.0, 30.0)
    dates = pd.bdate_range("2020-01-01", periods=3)
    curve = static_zero_curve(mats, pd.DatetimeIndex(dates))
    rf = pd.Series(0.01, index=dates)
    h = 1 / 12
    for n in (2.0, 5.0, 10.0):
        y_n, y_s = interpolate(curve, n), interpolate(curve, n - h)
        realised = y_n * n - y_s * (n - h) - rf * h  # log return of the zero, less financing
        c = carry_rolldown(curve, n, rf, h, duration="zero")
        np.testing.assert_allclose(c.to_numpy(), realised.to_numpy(), rtol=0, atol=1e-15)


def test_carry_and_rolldown_of_a_par_bond_to_first_order() -> None:
    mats = (0.25, 1.0, 2.0, 5.0, 10.0, 30.0)
    dates = pd.bdate_range("2020-01-01", periods=1)
    curve = static_zero_curve(mats, pd.DatetimeIndex(dates))  # read here as par yields
    rf = pd.Series(0.01, index=dates)
    h = 1 / 12
    for n in (2.0, 10.0):
        y_n, y_s = float(interpolate(curve, n).iloc[0]), float(interpolate(curve, n - h).iloc[0])
        realised = bond_price(y_n, n - h, y_s) - 1.0 - 0.01 * h
        c = float(carry_rolldown(curve, n, rf, h).iloc[0])
        # first order only: the duration used is a par bond's at the new yield, while the
        # bond keeps its old coupon; the gap is about 1% of the month's carry here
        assert c == pytest.approx(realised, rel=0.02)


def test_bond_formulas() -> None:
    assert bond_price(0.05, 10.0, 0.05) == pytest.approx(1.0)  # a par bond on a coupon date
    assert bond_price(0.05, 10.0, 0.06) < 1.0
    assert par_duration(0.0, 7.0) == pytest.approx(7.0)
    # bump the yield 1 bp: the price moves by duration x 1 bp
    d = float(par_duration(0.05, 10.0))
    move = (bond_price(0.05, 10.0, 0.0499) - bond_price(0.05, 10.0, 0.0501)) / 2
    assert move == pytest.approx(d * 0.0001, rel=1e-4)
    curve = static_zero_curve((1.0, 5.0), pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=1)))
    with pytest.raises(InvalidParameterError):
        interpolate(curve, 7.0)
    with pytest.raises(InvalidParameterError):
        carry_rolldown(curve, 5.0, pd.Series(0.0, index=curve.index), 6.0)
