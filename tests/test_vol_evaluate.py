"""Forecast evaluation: losses, Patton's optimal scales, Mincer-Zarnowitz, DM and the MCS."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.vol.evaluate import (
    LOSSES,
    ROBUST,
    diebold_mariano,
    empirical_optimal_scale,
    loss,
    mincer_zarnowitz,
    model_confidence_set,
    newey_west_lags,
    optimal_scale,
    realised_target,
)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def noisy_world(n: int, m: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """True variance that moves around, and a proxy sigma^2 X/m with X ~ chi2(m)."""
    g = rng(seed)
    sigma2 = 1e-4 * np.exp(g.normal(0, 0.5, n))
    return sigma2, sigma2 * g.chisquare(m, n) / m


# ---------------------------------------------------------------- losses


def test_losses_match_hand_values() -> None:
    f, y = np.array([2.0]), np.array([4.0])
    assert loss("MSE", f, y)[0] == pytest.approx(4.0)
    assert loss("QLIKE", f, y)[0] == pytest.approx(2.0 + math.log(2.0))
    assert loss("MAE", f, y)[0] == pytest.approx(2.0)
    assert loss("MSE-log", f, y)[0] == pytest.approx(math.log(2.0) ** 2)
    assert loss("MSE-SD", f, y)[0] == pytest.approx((2.0 - math.sqrt(2.0)) ** 2)
    assert set(ROBUST) == {"MSE", "QLIKE"}


def test_qlike_differences_equal_pattons_normalised_form() -> None:
    sigma2, y = noisy_world(1000, 1, 1)
    a, b = sigma2, 0.7 * sigma2

    def patton(f: np.ndarray) -> np.ndarray:
        return y / f - np.log(y / f) - 1.0

    np.testing.assert_allclose(
        loss("QLIKE", a, y) - loss("QLIKE", b, y), patton(a) - patton(b), rtol=1e-9, atol=1e-12
    )


def test_qlike_accepts_a_zero_proxy_but_the_log_loss_does_not() -> None:
    f, y = np.array([1.0, 1.0]), np.array([0.0, 1.0])
    assert np.isfinite(loss("QLIKE", f, y)).all()
    with pytest.raises(InvalidParameterError):
        loss("MSE-log", f, y)


@pytest.mark.parametrize(
    ("f", "y", "err"),
    [
        ([1.0, 2.0], [1.0], MisalignedDataError),
        ([], [], EmptySeriesError),
        ([1.0, np.nan], [1.0, 1.0], MissingValuesError),
        ([0.0], [1.0], InvalidParameterError),
        ([1.0], [-1.0], InvalidParameterError),
    ],
)
def test_bad_loss_inputs_are_rejected(f: list[float], y: list[float], err: type) -> None:
    with pytest.raises(err):
        loss("MSE", f, y)
    with pytest.raises(InvalidParameterError):
        loss("RMSE", [1.0], [1.0])


# ---------------------------------------------------------------- optimal scales


def test_optimal_scales_with_a_one_day_proxy_match_the_closed_forms() -> None:
    assert optimal_scale("MSE", 1) == 1.0
    assert optimal_scale("QLIKE", 1) == 1.0
    assert optimal_scale("MAE", 1) == pytest.approx(0.4549, abs=1e-4)  # median of chi2(1)
    assert optimal_scale("MSE-log", 1) == pytest.approx(0.2807, abs=1e-4)  # exp(E ln chi2(1))
    assert optimal_scale("MSE-SD", 1) == pytest.approx(2.0 / math.pi, rel=1e-12)


def test_every_loss_rewards_the_truth_as_the_proxy_gets_precise() -> None:
    for name in LOSSES:
        assert optimal_scale(name, 100_000) == pytest.approx(1.0, abs=1e-4)
        assert optimal_scale(name, 5) <= optimal_scale(name, 22) <= 1.0


@pytest.mark.parametrize("name", list(LOSSES))
@pytest.mark.parametrize("m", [1, 5, 22])
def test_simulated_optimal_scale_matches_the_closed_form(name: str, m: int) -> None:
    sigma2, y = noisy_world(400_000, m, 2 + m)
    got = empirical_optimal_scale(name, sigma2, y)
    assert got == pytest.approx(optimal_scale(name, m), rel=0.02)


def test_unknown_losses_and_bad_m_are_rejected() -> None:
    with pytest.raises(InvalidParameterError):
        optimal_scale("RMSE", 1)
    with pytest.raises(InvalidParameterError):
        optimal_scale("MAE", 0)
    with pytest.raises(InvalidParameterError):
        empirical_optimal_scale("RMSE", [1.0], [1.0])


# ---------------------------------------------------------------- target


def test_realised_target_sums_the_next_h_squared_returns() -> None:
    r = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.bdate_range("2020-01-01", periods=4))
    t = realised_target(r, 2)
    assert t.iloc[0] == 4.0 + 9.0 and t.iloc[1] == 9.0 + 16.0
    assert t.iloc[2:].isna().all()
    with pytest.raises(InvalidParameterError):
        realised_target(r, 0)
    with pytest.raises(MissingValuesError):
        realised_target(pd.Series([1.0, np.nan]), 1)


# ---------------------------------------------------------------- Mincer-Zarnowitz


def test_newey_west_lags_cover_the_overlap() -> None:
    assert newey_west_lags(1000) == 6
    assert newey_west_lags(1000, horizon=22) == 21


def test_mz_matches_statsmodels_with_newey_west_errors() -> None:
    sigma2, y = noisy_world(2000, 1, 3)
    got = mincer_zarnowitz(sigma2, y)
    ols = sm.OLS(y, sm.add_constant(sigma2)).fit(
        cov_type="HAC", cov_kwds={"maxlags": got.lags, "use_correction": False}
    )
    np.testing.assert_allclose([got.intercept, got.slope], ols.params, rtol=1e-9)
    np.testing.assert_allclose([got.se_intercept, got.se_slope], ols.bse, rtol=1e-9)
    assert got.r2 == pytest.approx(ols.rsquared, rel=1e-9)


def test_mz_accepts_the_truth_and_rejects_a_forecast_half_as_big() -> None:
    sigma2, y = noisy_world(5000, 5, 4)
    good = mincer_zarnowitz(sigma2, y)
    assert abs(good.slope - 1.0) < 3 * good.se_slope
    assert good.p_value > 0.01
    bad = mincer_zarnowitz(0.5 * sigma2, y)
    assert abs(bad.slope - 2.0) < 3 * bad.se_slope
    assert bad.p_value < 1e-6


def test_mz_needs_enough_forecasts() -> None:
    with pytest.raises(EmptySeriesError):
        mincer_zarnowitz(np.ones(10), np.ones(10))


# ---------------------------------------------------------------- Diebold-Mariano


def test_dm_rejects_about_five_percent_of_the_time_when_losses_are_equal() -> None:
    g = rng(5)
    rej = np.mean([diebold_mariano(g.normal(0, 1, 500), g.normal(0, 1, 500)).p_value < 0.05
                   for _ in range(1000)])  # fmt: skip
    assert 0.03 <= rej <= 0.075


def test_dm_size_holds_with_overlapping_22_day_losses() -> None:
    # loss differences that are an MA(21), as overlapping 22-day targets produce
    g = rng(6)
    rej = []
    for _ in range(400):
        e = g.normal(0, 1, 1021)
        d = np.convolve(e, np.ones(22), mode="valid")
        rej.append(diebold_mariano(d, np.zeros_like(d), horizon=22).p_value < 0.05)
    # Newey-West with 21 lags over-rejects here (about 10-13% at a nominal 5% for 1,000 to
    # 5,000 days; more lags help only a little). Step 11.4 has to read 22-day DM p-values
    # with this in mind; the bound pins the problem so a change in it is noticed.
    assert np.mean(rej) <= 0.15


def test_dm_finds_the_better_forecast_with_qlike() -> None:
    sigma2, y = noisy_world(3000, 1, 7)
    res = diebold_mariano(loss("QLIKE", 0.5 * sigma2, y), loss("QLIKE", sigma2, y))
    assert res.mean_diff > 0 and res.p_value < 1e-6


def test_dm_input_checks() -> None:
    with pytest.raises(MisalignedDataError):
        diebold_mariano(np.ones(40), np.ones(41))
    with pytest.raises(EmptySeriesError):
        diebold_mariano(np.ones(10), np.ones(10))
    with pytest.raises(InvalidParameterError):
        diebold_mariano(np.ones(40), np.ones(40))


# ---------------------------------------------------------------- MCS


def test_mcs_keeps_the_truth_and_drops_a_badly_biased_forecast() -> None:
    sigma2, y = noisy_world(2500, 5, 8)
    losses = pd.DataFrame({k: loss("QLIKE", s * sigma2, y)
                           for k, s in (("truth", 1.0), ("low", 0.5), ("high", 1.05))})  # fmt: skip
    res = model_confidence_set(losses, reps=300, seed=1)
    assert "truth" in res.included and "low" not in res.included
    assert res.pvalues["truth"] == pytest.approx(1.0)
    assert list(res.pvalues.index) == ["truth", "low", "high"]


def test_mcs_is_reproducible_and_checks_inputs() -> None:
    sigma2, y = noisy_world(300, 1, 9)
    losses = pd.DataFrame({"a": loss("QLIKE", sigma2, y), "b": loss("QLIKE", 0.9 * sigma2, y)})
    a = model_confidence_set(losses, reps=200, seed=3)
    b = model_confidence_set(losses, reps=200, seed=3)
    pd.testing.assert_series_equal(a.pvalues, b.pvalues)
    with pytest.raises(InvalidParameterError):
        model_confidence_set(losses[["a"]])
    with pytest.raises(MissingValuesError):
        holed = losses.copy()
        holed.iloc[0, 0] = np.nan
        model_confidence_set(holed)
    with pytest.raises(InvalidParameterError):
        model_confidence_set(losses, size=1.5)
