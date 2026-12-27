"""Known answers for the VaR and ES backtests (Pillar 9 step 9.2)."""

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
from quant_research.risk import backtests as bt
from quant_research.risk import var as p5
from quant_research.risk.closed_form import normal_es, normal_var, t_es, t_var
from quant_research.risk.measures import HistoricalSimulation
from quant_research.studies import pillar9_backtests as study


@pytest.mark.parametrize("x", [0, 1, 3, 10, 25])
def test_kupiec_matches_pillar5(x: int) -> None:
    h = np.zeros(1000, dtype=int)
    h[:x] = 1
    ours = bt.kupiec(h, 0.99)
    theirs = p5.kupiec_pof(x, 1000, 0.99)
    assert ours.stat == pytest.approx(theirs["lr"], abs=1e-10)
    assert ours.p_value == pytest.approx(theirs["p_value"], abs=1e-6)  # LR rounding at x = 10


def test_traffic_light_reproduces_basel_zones() -> None:
    zones = [bt.traffic_light(x, 250, 0.99) for x in range(15)]
    assert zones[:5] == ["green"] * 5
    assert zones[5:10] == ["yellow"] * 5
    assert zones[10:] == ["red"] * 5


def test_christoffersen_independence_hand_computed() -> None:
    h = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    # transitions: n00=4, n01=2, n10=2, n11=1
    pi01, pi11, pi = 2 / 6, 1 / 3, 3 / 9
    l1 = 4 * math.log(1 - pi01) + 2 * math.log(pi01) + 2 * math.log(1 - pi11) + math.log(pi11)
    l0 = 6 * math.log(1 - pi) + 3 * math.log(pi)
    assert bt.christoffersen_independence(h).stat == pytest.approx(-2 * (l0 - l1), abs=1e-12)


def test_christoffersen_detects_clustering_and_handles_edge_cells() -> None:
    clustered = np.zeros(1000, dtype=int)
    clustered[500:510] = 1
    assert bt.christoffersen_independence(clustered).p_value < 1e-6
    assert bt.christoffersen_independence(np.zeros(500, dtype=int)).stat == 0.0
    spread = np.zeros(1000, dtype=int)
    spread[::100] = 1  # ten isolated hits, n11 = 0
    assert bt.christoffersen_independence(spread).p_value > 0.1


def test_conditional_coverage_is_the_sum() -> None:
    h = np.random.default_rng(1).binomial(1, 0.02, 800)
    cc = bt.christoffersen_cc(h, 0.99)
    total = bt.kupiec(h, 0.99).stat + bt.christoffersen_independence(h).stat
    assert cc.stat == pytest.approx(total) and cc.df == 2


def test_dq_size_on_correct_forecasts() -> None:
    """With iid breaches at the right rate the DQ test should reject about 5% of the time."""
    rng = np.random.default_rng(5)
    rej = 0
    reps = 400
    for _ in range(reps):
        sigma = np.exp(0.3 * rng.standard_normal(1000))
        r = sigma * rng.standard_normal(1000)
        rej += bt.dq_test(r, sigma * normal_var(0.99), 0.99).p_value < 0.05
    assert 0.02 <= rej / reps <= 0.12


def test_dq_rejects_a_forecast_that_ignores_volatility() -> None:
    rng = np.random.default_rng(6)
    sigma = np.repeat(np.array([0.5, 2.0]), 1000)
    r = sigma * rng.standard_normal(2000)
    flat = np.full(2000, normal_var(0.99) * math.sqrt(np.mean(sigma**2)))
    assert bt.dq_test(r, flat, 0.99).p_value < 0.001


def test_z2_known_values_and_unbiased_under_the_null() -> None:
    r = np.full(100, 0.01)  # no breaches at all
    assert bt.z2_stat(r, np.ones(100), np.ones(100) * 1.2, 0.975) == pytest.approx(1.0)
    rng = np.random.default_rng(7)
    nu = 5.0
    z = rng.standard_t(nu, (2000, 500)) * math.sqrt((nu - 2) / nu)
    null = bt.z2_null(z, np.full(500, t_var(0.975, nu)), np.full(500, t_es(0.975, nu)), 0.975)
    assert abs(null.mean()) < 0.02
    p = bt.z2_test(float(np.quantile(null, 0.05)), null)
    assert p == pytest.approx(0.05, abs=0.01)


def test_z2_scale_invariance_of_the_location_scale_null() -> None:
    rng = np.random.default_rng(8)
    z = rng.standard_normal((500, 300))
    sigma = np.exp(rng.standard_normal(300))
    v, e = normal_var(0.975), normal_es(0.975)
    a = bt.z2_null(z * sigma, sigma * v, sigma * e, 0.975)
    b = bt.z2_null(z, np.full(300, v), np.full(300, e), 0.975)
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_fz0_is_minimised_by_the_true_var_and_es() -> None:
    r = np.random.default_rng(9).standard_normal(400_000)
    v, e = normal_var(0.975), normal_es(0.975)
    n = r.size

    def score(dv: float, de: float) -> float:
        return float(bt.fz0_loss(r, np.full(n, v * dv), np.full(n, e * de), 0.975).mean())

    best = score(1.0, 1.0)
    for dv, de in [(0.9, 1.0), (1.1, 1.1), (1.0, 1.15), (0.85, 0.85), (1.2, 1.2)]:
        assert best < score(dv, de)


def test_fz0_compare_points_to_the_better_model() -> None:
    rng = np.random.default_rng(10)
    sigma = np.exp(0.4 * rng.standard_normal(5000))
    r = sigma * rng.standard_normal(5000)
    good = (sigma * normal_var(0.975), sigma * normal_es(0.975))
    low = (0.7 * good[0], 0.7 * good[1])
    res = bt.fz0_compare(r, low, good, 0.975)
    assert res.mean_diff > 0 and res.p_value < 0.01


def test_backtests_fail_loudly() -> None:
    r = np.zeros(100)
    with pytest.raises(MisalignedDataError):
        bt.hits(r, np.ones(99))
    with pytest.raises(MissingValuesError):
        bt.hits(np.r_[r[:-1], np.nan], np.ones(100))
    with pytest.raises(InvalidParameterError):
        bt.hits(r, np.zeros(100))
    with pytest.raises(InvalidParameterError):
        bt.z2_stat(r, np.ones(100), np.full(100, 0.5), 0.975)
    with pytest.raises(InvalidParameterError):
        bt.kupiec(np.array([0, 2, 1]), 0.99)
    with pytest.raises(EmptySeriesError):
        bt.dq_test(r[:20], np.ones(20), 0.99)
    with pytest.raises(EmptySeriesError):
        bt.z2_test(0.0, np.zeros(10))
    with pytest.raises(InvalidParameterError):
        bt.traffic_light(5, 3)


def test_breach_summary_fields() -> None:
    rng = np.random.default_rng(11)
    r = rng.standard_normal(1000)
    s = bt.breach_summary(r, np.full(1000, normal_var(0.99)), 0.99)
    assert s["expected"] == pytest.approx(10.0)
    assert 0 <= s["kupiec_p"] <= 1 and s["breaches"] == float((r < -normal_var(0.99)).sum())


# ------------------------------------------------------------------ the size and power study


def test_fast_historical_simulation_matches_the_measure() -> None:
    r = np.random.default_rng(12).standard_t(4, 900) * 0.01
    fast = study.hs_fast(r)
    slow = HistoricalSimulation(250).forecast(r, 250)
    np.testing.assert_allclose(fast[0], slow.var99, rtol=1e-12)
    np.testing.assert_allclose(fast[1], slow.var975, rtol=1e-12)
    np.testing.assert_allclose(fast[2], slow.es975, rtol=1e-12)


def test_size_power_study_small_run() -> None:
    d = study.size_power_study(reps=40, lengths=(500,), null_sims=1000)
    assert set(d["forecast"]) == set(study.FORECASTS) and set(d["test"]) == set(study.TESTS)
    oracle = d[d["forecast"] == study.FORECASTS[0]].set_index("test")["reject"]
    low = d[d["forecast"] == "Oracle x 0.8"].set_index("test")["reject"]
    assert oracle["Kupiec"] <= 0.2 and low["Kupiec"] > oracle["Kupiec"]


def test_fz0_study_small_run() -> None:
    d = study.fz0_study(reps=30, lengths=(500,))
    assert d.loc[0, "comparison"].endswith("(size)")
    assert (d["wrong"] <= 0.3).all()


def test_dq_stats_match_the_chi_square_version() -> None:
    rng = np.random.default_rng(31)
    r = rng.standard_normal(1500)
    v = np.full(r.size, normal_var(0.99)) * np.exp(0.2 * rng.standard_normal(r.size))
    y = (r < -v).astype(float) - 0.01
    assert bt.dq_stats(y, v, 0.99)[0] == pytest.approx(bt.dq_test(r, v, 0.99).stat, rel=1e-9)


def test_dq_stats_defined_without_hits() -> None:
    v = np.linspace(1.0, 2.0, 200)
    y = np.full((2, 200), -0.01)  # no hits at all: X'X is singular
    out = bt.dq_stats(y, v, 0.99)
    assert np.isfinite(out).all() and np.all(out >= 0)


def test_simulated_dq_holds_its_size_on_correct_forecasts() -> None:
    # oracle forecasts on simulated GARCH-t markets: the simulated p-value should reject
    # about 5%; 200 samples give a binomial sd of 1.5 points
    rng = np.random.default_rng(32)
    rejected = 0
    reps = 200
    for _ in range(reps):
        r, s2 = study.simulate_garch(study.SPEC, 1000 + study.HS_WINDOW, rng)
        fc = study.market_forecasts(r, s2)[study.FORECASTS[0]]
        res = bt.dq_test_simulated(r[study.HS_WINDOW :], fc[0], 0.99, rng, sims=500)
        rejected += res.p_value < 0.05
    assert 0.01 <= rejected / reps <= 0.10


def test_simulated_dq_rejects_a_slow_forecast_and_fails_loudly() -> None:
    rng = np.random.default_rng(33)
    sigma = np.repeat(np.array([0.5, 2.0]), 1000)
    r = sigma * rng.standard_normal(2000)
    const = np.full(2000, normal_var(0.99) * math.sqrt(np.mean(sigma**2)))
    assert bt.dq_test_simulated(r, const, 0.99, rng, sims=500).p_value < 0.05
    with pytest.raises(InvalidParameterError):
        bt.dq_test_simulated(r, const, 0.99, rng, sims=10)
    with pytest.raises(EmptySeriesError):
        bt.dq_test_simulated(r[:30], const[:30], 0.99, rng)
