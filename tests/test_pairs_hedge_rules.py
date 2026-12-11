"""Hedge ratios, OU fit, s-score and rules: exact equivalences, no look-ahead, known answers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError
from quant_research.pairs.hedge import (
    KalmanNoise,
    fit_kalman,
    kalman_filtered_beta,
    kalman_hedge,
    rolling_ols,
)
from quant_research.pairs.ou import fit_ou, rolling_s_score
from quant_research.pairs.rules import SScoreRule
from quant_research.pairs.simulate import PairSpec, simulate_pair
from quant_research.validation.synthetic import ou


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# white-noise spread (half-life far below a day) so the Kalman model is exactly right
WHITE = 1e-3


# ---------------------------------------------------------------- rolling OLS


def test_rolling_ols_matches_a_direct_fit_on_the_previous_window() -> None:
    p = simulate_pair(PairSpec(n=400, beta=1.3), rng(1))
    h = rolling_ols(p.y, p.x, window=60)
    assert np.isnan(h.beta[:60]).all()
    for t in (60, 200, 399):
        b, a = np.polyfit(p.x[t - 60 : t], p.y[t - 60 : t], 1)
        assert h.beta[t] == pytest.approx(b, rel=1e-9)
        assert h.alpha[t] == pytest.approx(a, rel=1e-9, abs=1e-12)


def test_rolling_ols_has_no_look_ahead() -> None:
    p = simulate_pair(PairSpec(n=300), rng(2))
    full = rolling_ols(p.y, p.x, 50).beta
    cut = rolling_ols(p.y[:201], p.x[:201], 50).beta
    assert np.allclose(full[:201], cut, equal_nan=True)


# ---------------------------------------------------------------- Kalman


def test_kalman_without_state_noise_is_recursive_least_squares() -> None:
    p = simulate_pair(PairSpec(n=300, beta=0.7, alpha=0.2, half_life=WHITE), rng(3))
    fb = kalman_filtered_beta(p.y, p.x, KalmanNoise(0.0, 0.0, 0.01))
    for t in (20, 100, 299):
        b, _ = np.polyfit(p.x[: t + 1], p.y[: t + 1], 1)
        assert fb[t] == pytest.approx(b, abs=1e-6)


def test_kalman_prediction_is_yesterdays_filtered_value() -> None:
    p = simulate_pair(PairSpec(n=200), rng(4))
    noise = KalmanNoise(1e-4, 1e-3, 0.005)
    h = kalman_hedge(p.y, p.x, noise, burn_in=20)
    fb = kalman_filtered_beta(p.y, p.x, noise)
    assert np.allclose(h.beta[20:], fb[19:-1])
    assert np.isnan(h.beta[:20]).all()


def test_kalman_has_no_look_ahead() -> None:
    p = simulate_pair(PairSpec(n=300, beta_sigma=0.002), rng(5))
    noise = KalmanNoise(1e-4, 2e-3, 0.005)
    full = kalman_hedge(p.y, p.x, noise).beta
    cut = kalman_hedge(p.y[:151], p.x[:151], noise).beta
    assert np.allclose(full[:151], cut, equal_nan=True)


def test_mle_recovers_the_noise_levels() -> None:
    spec = PairSpec(n=4000, beta_sigma=0.003, half_life=WHITE, spread_sigma=0.004)
    p = simulate_pair(spec, rng(6))
    fit = fit_kalman(p.y, p.x)
    assert fit.q_beta == pytest.approx(0.003, rel=0.3)
    assert fit.r == pytest.approx(0.004, rel=0.1)


def test_kalman_tracks_a_drifting_ratio_better_than_rolling_ols() -> None:
    spec = PairSpec(n=2000, beta_sigma=0.003, half_life=WHITE)
    p = simulate_pair(spec, rng(7))
    k = kalman_hedge(p.y, p.x, fit_kalman(p.y, p.x)).beta
    rmse = {}
    for name, est in (("kalman", k), ("ols60", rolling_ols(p.y, p.x, 60).beta),
                      ("ols250", rolling_ols(p.y, p.x, 250).beta)):  # fmt: skip
        rmse[name] = float(np.sqrt(np.mean((est[250:] - p.beta[250:]) ** 2)))
    assert rmse["kalman"] < rmse["ols60"] and rmse["kalman"] < rmse["ols250"]


def test_hedge_inputs_are_checked() -> None:
    p = simulate_pair(PairSpec(n=100), rng(0))
    with pytest.raises(InvalidParameterError):
        rolling_ols(p.y, p.x, window=2)
    with pytest.raises(InvalidParameterError):
        rolling_ols(p.y, p.x, window=100)
    with pytest.raises(InvalidParameterError):
        KalmanNoise(-1.0, 0.0, 0.01)
    with pytest.raises(InvalidParameterError):
        KalmanNoise(0.0, 0.0, 0.0)
    with pytest.raises(InvalidParameterError):
        kalman_hedge(p.y, p.x, KalmanNoise(0.0, 0.0, 0.01), burn_in=1)


# ---------------------------------------------------------------- OU and s-score


def test_ou_fit_recovers_the_truth_on_a_long_sample() -> None:
    x = ou(50_000, half_life=15.0, sigma=0.01, r=rng(8), mean=0.3)
    f = fit_ou(x)
    assert f.half_life == pytest.approx(15.0, rel=0.08)
    assert f.mean == pytest.approx(0.3, abs=0.01)
    phi = 0.5 ** (1 / 15)
    assert f.sigma_eq == pytest.approx(0.01 / math.sqrt(1 - phi**2), rel=0.03)


def test_bias_correction_moves_short_window_half_lives_towards_the_truth() -> None:
    raw, fixed = [], []
    for s in range(400):
        x = ou(120, half_life=20.0, sigma=0.01, r=rng(1000 + s))
        raw.append(fit_ou(x).half_life)
        fixed.append(fit_ou(x, bias_correct=True).half_life)
    assert np.median(raw) < 20.0
    assert abs(np.median(fixed) - 20.0) < abs(np.median(raw) - 20.0)


def test_no_reversion_gives_an_infinite_half_life() -> None:
    x = np.cumsum(np.full(100, 0.01)) ** 1.5 + rng(9).normal(0, 1e-4, 100)  # explosive
    f = fit_ou(x)
    assert f.phi >= 1.0 and math.isinf(f.half_life) and math.isinf(f.sigma_eq)


def test_s_score_by_hand_and_without_look_ahead() -> None:
    x = ou(400, half_life=10.0, sigma=0.01, r=rng(10))
    s = rolling_s_score(x, window=60)
    assert np.isnan(s[:59]).all()
    f = fit_ou(x[100:160])
    assert s[159] == pytest.approx((x[159] - f.mean) / f.sigma_eq)
    assert np.allclose(rolling_s_score(x[:250], 60), s[:250], equal_nan=True)


# ---------------------------------------------------------------- rules


def test_rule_positions_by_hand() -> None:
    s = [0.0, 1.3, 1.0, 0.4, -1.3, -0.6, -0.4, float("nan"), -2.0]
    assert SScoreRule().positions(s).tolist() == [0, -1, -1, 0, 1, 1, 0, 0, 1]


def test_stop_exits_and_waits_for_the_score_to_come_back() -> None:
    s = [1.5, 3.5, 2.0, 1.0, 1.5]
    assert SScoreRule(stop=3.0).positions(s).tolist() == [-1, 0, 0, 0, -1]


def test_rule_inputs_are_checked() -> None:
    with pytest.raises(InvalidParameterError):
        SScoreRule(open=0.5, close=0.5)
    with pytest.raises(InvalidParameterError):
        SScoreRule(stop=1.0)
    with pytest.raises(InvalidParameterError):
        SScoreRule().positions(np.zeros((2, 2)))
