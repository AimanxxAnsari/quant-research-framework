"""Volatility targeting: weights, costs, duration, metrics and the Sharpe-difference test."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.vol.simulate import GarchSpec, oracle, simulate_garch
from quant_research.vol.targeting import (
    matched,
    max_drawdown,
    metrics,
    par_bond_duration,
    run_targeting,
    sharpe,
    sharpe_difference,
    target_weights,
    treasury_cost,
    vol_of_vol,
)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def par_price(y: float, coupon: float, years: float) -> float:
    """Price per 1 of face, semiannual coupons, by summing cash flows."""
    n = int(round(2 * years))
    k = np.arange(1, n + 1)
    return float(np.sum(coupon / 2 / (1 + y / 2) ** k) + 1 / (1 + y / 2) ** n)


# ---------------------------------------------------------------- weights and costs


def test_weights_scale_inversely_with_forecast_volatility_and_respect_the_cap() -> None:
    daily_var = np.array([0.10**2 / 252, 0.20**2 / 252, 0.01**2 / 252])
    w = target_weights(daily_var, sigma_target=0.10, cap=4.0)
    np.testing.assert_allclose(w, [1.0, 0.5, 4.0])


@pytest.mark.parametrize("maturity", [2.0, 10.0, 30.0])
@pytest.mark.parametrize("y", [0.005, 0.04, 0.12])
def test_par_duration_equals_the_price_derivative(maturity: float, y: float) -> None:
    h = 1e-6
    p0 = par_price(y, y, maturity)
    slope = (par_price(y + h, y, maturity) - par_price(y - h, y, maturity)) / (2 * h)
    assert par_bond_duration([y], maturity)[0] == pytest.approx(-slope / p0, rel=1e-6)
    assert p0 == pytest.approx(1.0, abs=1e-12)  # a par bond prices at par


def test_par_duration_tends_to_maturity_at_zero_yield() -> None:
    assert par_bond_duration([0.0, 1e-9], 10.0) == pytest.approx([10.0, 10.0], rel=1e-6)


def test_treasury_costs_match_the_registered_examples() -> None:
    bp = 1e-4
    assert treasury_cost([0.04], 2)[0] / bp == pytest.approx(0.48, abs=0.01)
    assert treasury_cost([0.04], 10)[0] / bp == pytest.approx(2.04, abs=0.01)
    assert treasury_cost([0.04], 30)[0] / bp == pytest.approx(4.35, abs=0.01)


def test_run_targeting_charges_costs_on_weight_changes() -> None:
    w = np.array([1.0, 2.0, 2.0, 0.5])
    r = np.array([0.01, -0.02, 0.0, 0.03])
    run = run_targeting(w, r, cost=0.001)
    np.testing.assert_allclose(run.turnover, [1.0, 1.0, 0.0, 1.5])
    np.testing.assert_allclose(run.returns, w * r - 0.001 * run.turnover)


def test_bad_targeting_inputs_are_rejected() -> None:
    with pytest.raises(InvalidParameterError):
        target_weights([0.0, 1e-4], 0.1)
    with pytest.raises(MissingValuesError):
        target_weights([np.nan], 0.1)
    with pytest.raises(MisalignedDataError):
        run_targeting([1.0, 1.0], [0.0], 0.0)
    with pytest.raises(InvalidParameterError):
        run_targeting([1.0], [0.0], -1.0)
    with pytest.raises(InvalidParameterError):
        par_bond_duration([0.03], 0.0)


# ---------------------------------------------------------------- metrics


def test_max_drawdown_on_a_hand_path() -> None:
    assert max_drawdown([0.10, -0.50, 0.20]) == pytest.approx(0.5)
    assert max_drawdown([0.01, 0.02]) == 0.0
    with pytest.raises(InvalidParameterError):
        max_drawdown([-1.0])


def test_scale_free_measures_ignore_leverage_and_matched_fixes_the_vol() -> None:
    r = simulate_garch(GarchSpec(), 3000, rng(1))[0] + 2e-4
    for f in (sharpe, vol_of_vol):
        assert f(3 * r) == pytest.approx(f(r), rel=1e-9)
    assert np.std(matched(r), ddof=1) * math.sqrt(252) == pytest.approx(0.10, rel=1e-12)
    a, b = metrics(r), metrics(5 * r)
    for k in ("sharpe", "vol_of_vol", "skew", "max_dd_matched", "worst_1pct_matched"):
        assert a[k] == pytest.approx(b[k], rel=1e-9)


def test_targeting_with_the_true_variance_holds_the_volatility_steady() -> None:
    # known answer: w r = sigma* z / sqrt(252), so the targeted vol is sigma* every day
    spec = GarchSpec(nu=None)
    r, _ = simulate_garch(spec, 6000, rng(2))
    v = oracle(spec).forecast(r, 500, (1,))[:-1, 0]  # forecast at t for day t+1
    w = target_weights(v, 0.10, cap=100.0)
    run = run_targeting(w, r[501:], 0.0)
    assert np.std(run.returns, ddof=1) * math.sqrt(252) == pytest.approx(0.10, rel=0.03)
    assert vol_of_vol(run.returns) < 0.5 * vol_of_vol(r[501:])
    m = metrics(run.returns, run, cap=100.0)
    assert m["at_cap"] == 0.0 and m["turnover"] > 0


# ---------------------------------------------------------------- Sharpe difference


def test_identical_strategies_have_no_sharpe_difference() -> None:
    r = rng(3).normal(3e-4, 0.01, 2000)
    res = sharpe_difference(r, r, reps=200)
    assert res.diff == 0.0 and res.p_value == 1.0


def test_a_clearly_better_strategy_is_detected() -> None:
    g = rng(4)
    base = g.normal(0, 0.01, 4000)
    better = base + g.normal(0, 0.002, 4000) + 1.5e-3
    res = sharpe_difference(better, base, reps=500)
    assert res.diff > 1.0 and res.p_value < 0.01 and res.ci_low > 0


def test_sharpe_difference_rarely_rejects_equal_strategies() -> None:
    g = rng(5)
    rej = [sharpe_difference(g.normal(2e-4, 0.01, 1500), g.normal(2e-4, 0.01, 1500),
                             reps=200, seed=s).p_value < 0.05 for s in range(60)]  # fmt: skip
    assert np.mean(rej) <= 0.15


def test_sharpe_difference_input_checks() -> None:
    with pytest.raises(MisalignedDataError):
        sharpe_difference(np.ones(300), np.ones(301))
    with pytest.raises(EmptySeriesError):
        sharpe_difference(np.ones(20), np.ones(20))
