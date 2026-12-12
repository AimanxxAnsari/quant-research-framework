"""Building blocks of the Pillar 6 real-data study: distance rule, stop-loss layer, par-bond
durations, butterfly weights, Treasury costs and the Ledoit-Wolf Sharpe-difference test."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_research.data.public_prices import par_price
from quant_research.errors import InvalidParameterError, MissingValuesError
from quant_research.pairs.curve import (
    butterfly_bond_weights,
    par_modified_duration,
    treasury_cost_bps,
)
from quant_research.pairs.ou import rolling_s_score
from quant_research.pairs.rules import DistanceRule, with_stop
from quant_research.pairs.sharpe_diff import sharpe_difference

# ---------------------------------------------------------------- distance rule


def test_distance_rule_opens_beyond_k_sd_and_closes_at_the_mean() -> None:
    d = np.array([0.0, 1.5, 2.5, 1.0, 0.1, -0.2, -2.1, -1.0, 0.0, 3.0])
    pos = DistanceRule(2.0).positions(d, mean=0.0, sd=1.0)
    assert pos.tolist() == [0, 0, -1, -1, -1, 0, 1, 1, 0, -1]


def test_distance_rule_missing_value_closes() -> None:
    pos = DistanceRule(2.0).positions([3.0, np.nan, 1.0], mean=0.0, sd=1.0)
    assert pos.tolist() == [-1, 0, 0]


def test_distance_rule_rejects_bad_scale() -> None:
    with pytest.raises(InvalidParameterError):
        DistanceRule(2.0).positions([0.0, 1.0], mean=0.0, sd=0.0)


# ---------------------------------------------------------------- stop-loss layer


def test_stop_fires_only_against_the_trade() -> None:
    base = np.array([1, 1, 1, 1, 0, -1, -1, -1], dtype=float)
    z = np.array([-2.5, -3.9, -4.0, -1.0, 0.0, 2.5, 5.0, 1.0])
    assert with_stop(base, z, 4.0).tolist() == [1, 1, 0, 0, 0, -1, 0, 0]


def test_stop_does_not_fire_when_the_trade_is_winning() -> None:
    base = np.ones(4)
    z = np.array([1.0, 4.5, 6.0, 2.0])  # long spread and z far above zero: a profit
    assert with_stop(base, z, 4.0).tolist() == [1, 1, 1, 1]


def test_no_reentry_until_the_base_rule_goes_flat() -> None:
    base = np.array([-1, -1, -1, -1, 0, -1], dtype=float)
    z = np.array([2.0, 4.2, 3.0, 2.0, 0.3, 2.1])
    assert with_stop(base, z, 4.0).tolist() == [-1, 0, 0, 0, 0, -1]


def test_without_stops_the_layer_changes_nothing() -> None:
    rng = np.random.default_rng(0)
    base = rng.choice([-1.0, 0.0, 1.0], size=200)
    assert np.array_equal(with_stop(base, rng.normal(size=200), 1e9), base)


# ---------------------------------------------------------------- s-score half-life cap


def test_half_life_cap_removes_slow_fits() -> None:
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=400)) * 0.01  # random walk: fitted half-lives are long
    free = rolling_s_score(x, 60)
    capped = rolling_s_score(x, 60, max_half_life=5.0)
    assert np.isfinite(capped).sum() < np.isfinite(free).sum()
    both = np.isfinite(capped)
    assert np.allclose(capped[both], free[both])


# ---------------------------------------------------------------- curve


@pytest.mark.parametrize("m", [2.0, 5.0, 10.0, 30.0])
@pytest.mark.parametrize("y", [0.001, 0.04, 0.08])
def test_par_duration_matches_a_numerical_derivative(m: float, y: float) -> None:
    h = 1e-6
    up = par_price(np.array(y + h), np.array(y), np.array(m))
    dn = par_price(np.array(y - h), np.array(y), np.array(m))
    numeric = -(up - dn) / (2 * h) / 1.0  # par price is 1
    assert par_modified_duration(y, m) == pytest.approx(float(numeric), rel=1e-6)


def test_par_duration_at_zero_yield_is_the_maturity() -> None:
    assert par_modified_duration(0.0, 7.0) == pytest.approx(7.0)
    assert par_modified_duration(1e-10, 7.0) == pytest.approx(7.0, rel=1e-6)


def test_registered_cost_examples_at_four_percent() -> None:
    # pre-registration section 5: 2y 1.0, 10y 4.1, 20y 13.7, 30y 17.4 bp at a 4% yield
    for m, bp in ((2, 1.0), (10, 4.1), (20, 13.7), (30, 17.4)):
        d = float(par_modified_duration(0.04, m))
        assert treasury_cost_bps(m, d) == pytest.approx(bp, abs=0.05)


def test_butterfly_bond_weights_hedge_duration_and_scale_to_gross_one() -> None:
    w = np.array([-0.6, 1.0, -0.45])
    d = np.array([1.9, 4.5, 8.2])
    n = butterfly_bond_weights(w, d)
    assert np.abs(n).sum() == pytest.approx(1.0)
    assert n[1] > 0 and n[0] < 0 and n[2] < 0
    assert np.allclose(n * d / (n[1] * d[1]), w)  # dollar duration in proportion to w


# ---------------------------------------------------------------- Ledoit-Wolf


def test_identical_series_give_p_one() -> None:
    r = np.random.default_rng(2).normal(0.001, 0.01, 500)
    res = sharpe_difference(r, r, reps=50)
    assert res.difference == 0.0 and res.p_value == 1.0


def test_se_matches_the_iid_formula() -> None:
    # independent normal series: var(SR_a - SR_b) = (2 + SR_a^2 / 2 + SR_b^2 / 2) / T
    rng = np.random.default_rng(3)
    t = 20_000
    a, b = rng.normal(0.05, 1.0, t), rng.normal(0.0, 1.0, t)
    res = sharpe_difference(a, b, reps=1)
    expected = math.sqrt((2 + res.sharpe_a**2 / 2 + res.sharpe_b**2 / 2) / t)
    assert res.se == pytest.approx(expected, rel=0.05)


def test_large_difference_is_detected() -> None:
    rng = np.random.default_rng(4)
    a, b = rng.normal(0.2, 1.0, 1000), rng.normal(-0.2, 1.0, 1000)
    assert sharpe_difference(a, b, reps=200, seed=1).p_value < 0.01


def test_size_is_close_to_nominal_under_the_null() -> None:
    rng = np.random.default_rng(5)
    rejections = 0
    trials = 100
    for i in range(trials):
        common = rng.normal(size=500)
        a = 0.03 + 0.7 * common + 0.7 * rng.normal(size=500)
        b = 0.03 + 0.7 * common + 0.7 * rng.normal(size=500)
        rejections += sharpe_difference(a, b, reps=199, seed=i).p_value < 0.05
    assert rejections / trials < 0.12


def test_sharpe_difference_validates_inputs() -> None:
    with pytest.raises(MissingValuesError):
        sharpe_difference([0.1, np.nan] * 20, [0.1, 0.2] * 20)
    with pytest.raises(InvalidParameterError):
        sharpe_difference([0.1, 0.2], [0.1, 0.2, 0.3])
