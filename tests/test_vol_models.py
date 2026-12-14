"""Volatility models: parameter recovery, closed-form forecasts, units and input checks."""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from arch import arch_model

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MissingValuesError,
)
from quant_research.stats.volatility import ewma_variance
from quant_research.vol import Ewma, Garch, Har, RollingMean, core_models
from quant_research.vol.garch import SCALE
from quant_research.vol.har import FittedHar, har_features
from quant_research.vol.simulate import GarchSpec, oracle, simulate_garch

H = (1, 5, 22)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


GJR = GarchSpec("gjr", omega=2e-6, alpha=0.03, gamma=0.08, beta=0.90, nu=6.0)
EGARCH = GarchSpec("egarch", omega=-0.25, alpha=0.15, gamma=-0.06, beta=0.98, nu=6.0)


# ---------------------------------------------------------------- simulator


def test_garch_simulation_matches_its_unconditional_variance() -> None:
    spec = GarchSpec(nu=None)
    r, s2 = simulate_garch(spec, 200_000, rng(1))
    assert np.var(r) == pytest.approx(spec.unconditional_variance, rel=0.03)
    assert np.mean(s2) == pytest.approx(spec.unconditional_variance, rel=0.03)


def test_gjr_simulation_reacts_more_to_falls_than_rises() -> None:
    # news impact: the response to yesterday's squared return is alpha + gamma after a fall
    r, s2 = simulate_garch(GJR, 50_000, rng(2))
    impact = (s2[1:] - GJR.omega - GJR.beta * s2[:-1]) / r[:-1] ** 2
    np.testing.assert_allclose(impact[r[:-1] < 0], GJR.alpha + GJR.gamma, rtol=1e-6)
    np.testing.assert_allclose(impact[r[:-1] > 0], GJR.alpha, rtol=1e-6)
    assert np.var(r) == pytest.approx(GJR.unconditional_variance, rel=0.06)


def test_simulator_is_reproducible() -> None:
    a = simulate_garch(EGARCH, 500, rng(3))
    b = simulate_garch(EGARCH, 500, rng(3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.2, "beta": 0.85},  # explosive
        {"omega": -1e-6},
        {"nu": 2.0},
        {"gamma": 0.1},  # plain GARCH with a gamma
        {"kind": "egarch", "beta": 1.0},
        {"kind": "figarch"},
    ],
)
def test_bad_simulation_specs_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidParameterError):
        GarchSpec(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------- recovery


@pytest.mark.parametrize(
    ("spec", "dist"),
    [
        (GarchSpec(nu=6.0), "t"),
        (GarchSpec(nu=None), "normal"),
        (GJR, "t"),
        (EGARCH, "t"),
    ],
)
def test_fit_recovers_the_true_parameters(spec: GarchSpec, dist: str) -> None:
    r, _ = simulate_garch(spec, 10_000, rng(4))
    p = Garch(spec.kind, dist).fit(r).params  # type: ignore[arg-type]
    assert p["alpha"] == pytest.approx(spec.alpha, abs=0.03)
    assert p["beta"] == pytest.approx(spec.beta, abs=0.03)
    if spec.kind != "garch":
        assert p["gamma"] == pytest.approx(spec.gamma, abs=0.03)
    if spec.kind == "egarch":
        assert p["omega"] == pytest.approx(spec.omega, abs=0.15)
    else:
        assert p["omega"] == pytest.approx(spec.omega, rel=0.4)
    if dist == "t":
        assert p["nu"] == pytest.approx(spec.nu, abs=1.5)


def test_persistence_of_a_gjr_fit_counts_half_of_gamma() -> None:
    f = oracle(GJR)
    assert f.persistence == pytest.approx(GJR.persistence, rel=1e-12)


def test_fit_on_too_little_data_is_refused() -> None:
    with pytest.raises(EmptySeriesError):
        Garch().fit(np.full(100, 0.01))


# ---------------------------------------------------------------- forecasts


@pytest.mark.parametrize("spec", [GarchSpec(nu=6.0), GJR, EGARCH])
def test_true_parameters_give_the_true_next_day_variance(spec: GarchSpec) -> None:
    # once the start-up value has washed out, the filter reproduces the true variance
    r, s2 = simulate_garch(spec, 3000, rng(5))
    f = oracle(spec).forecast(r, 0, (1,))[:, 0]
    np.testing.assert_allclose(f[1000:-1], s2[1001:], rtol=1e-6)


@pytest.mark.parametrize("spec", [GarchSpec(nu=6.0), GJR])
def test_multi_step_forecast_follows_the_closed_form(spec: GarchSpec) -> None:
    # E[s2_{o+k}] = vbar + p^(k-1) (s2_{o+1} - vbar)
    r, _ = simulate_garch(spec, 1500, rng(6))
    fit = oracle(spec)
    got = fit.forecast(r, 1200, H)
    vbar, p = spec.unconditional_variance, spec.persistence
    nxt = fit.forecast(r, 1200, (1,))[:, 0]
    k = np.arange(22)
    paths = vbar + np.outer(nxt - vbar, p**k)
    np.testing.assert_allclose(got, np.cumsum(paths, axis=1)[:, [0, 4, 21]], rtol=1e-9)


def test_egarch_without_shocks_is_deterministic() -> None:
    spec = GarchSpec("egarch", omega=-0.3, alpha=0.0, gamma=0.0, beta=0.97, nu=None)
    r, _ = simulate_garch(spec, 600, rng(7))
    fit = oracle(spec)
    got = fit.forecast(r, 500, (22,))[:, 0]
    lv = np.log(fit.forecast(r, 500, (1,))[:, 0])
    total = np.zeros_like(lv)
    for _ in range(22):
        total += np.exp(lv)
        lv = spec.omega + spec.beta * lv
    np.testing.assert_allclose(got, total, rtol=1e-9)


def test_egarch_simulation_agrees_with_arch() -> None:
    r, _ = simulate_garch(EGARCH, 1200, rng(8))
    fit = Garch("egarch", "t", simulations=40_000).fit(r)
    ours = fit.forecast(r, 1100, (1, 22))
    fixed = arch_model(r * SCALE, mean="zero", vol="egarch", p=1, o=1, q=1, dist="t").fix(
        fit.raw_params
    )
    g = rng(9)
    theirs = fixed.forecast(horizon=22, start=1100, method="simulation", simulations=40_000,
                            rng=lambda size: g.standard_t(fit.params["nu"], size)
                            * math.sqrt((fit.params["nu"] - 2) / fit.params["nu"]),
                            reindex=False)  # fmt: skip
    v = np.asarray(theirs.variance) / SCALE**2
    np.testing.assert_allclose(ours[:, 0], v[:, 0], rtol=1e-9)
    np.testing.assert_allclose(ours[:, 1], v.sum(axis=1), rtol=0.02)


def test_egarch_forecasts_repeat_with_the_same_seed() -> None:
    r, _ = simulate_garch(EGARCH, 800, rng(10))
    fit = oracle(EGARCH)
    assert np.array_equal(fit.forecast(r, 700, H), fit.forecast(r, 700, H))


# ---------------------------------------------------------------- baselines


def test_ewma_matches_the_stats_toolkit_shifted_one_day() -> None:
    r, _ = simulate_garch(GarchSpec(), 400, rng(11))
    ours = Ewma().fit(r).forecast(r, 20, (1,))[:, 0]
    theirs = ewma_variance(pd.Series(r)).to_numpy()  # value at t is the forecast for t
    np.testing.assert_allclose(ours[:-1], theirs[21:], rtol=1e-10)


def test_rolling_mean_is_the_mean_of_the_last_21_squared_returns() -> None:
    r, _ = simulate_garch(GarchSpec(), 300, rng(12))
    got = RollingMean().fit(r).forecast(r, 20, H)
    want = pd.Series(r**2).rolling(21).mean().to_numpy()[20:]
    np.testing.assert_allclose(got[:, 0], want, rtol=1e-10)
    np.testing.assert_allclose(got[:, 2], 22 * want, rtol=1e-10)


def test_baselines_need_a_full_first_window() -> None:
    r, _ = simulate_garch(GarchSpec(), 100, rng(13))
    for model in (Ewma(), RollingMean()):
        with pytest.raises(InvalidParameterError):
            model.fit(r).forecast(r, 10, H)
    with pytest.raises(InvalidParameterError):
        Ewma(lam=1.0)


# ---------------------------------------------------------------- HAR


def test_har_features_are_trailing_means() -> None:
    r, _ = simulate_garch(GarchSpec(), 100, rng(14))
    f = har_features(r)
    assert np.isnan(f[:21]).all()
    o = 60
    assert f[o, 1] == pytest.approx(r[o] ** 2)
    assert f[o, 2] == pytest.approx(np.mean(r[o - 4 : o + 1] ** 2))
    assert f[o, 3] == pytest.approx(np.mean(r[o - 21 : o + 1] ** 2))


def test_har_coefficients_equal_statsmodels_ols() -> None:
    r, _ = simulate_garch(GarchSpec(), 2000, rng(15))
    fit = Har((5,)).fit(r)
    origins = np.arange(21, r.size - 5)
    y = np.array([np.sum(r[o + 1 : o + 6] ** 2) for o in origins])
    ols = sm.OLS(y, har_features(r)[origins]).fit()
    np.testing.assert_allclose(fit.coefs[0], ols.params, rtol=1e-8)


def test_har_on_constant_variance_returns_finds_no_dynamics() -> None:
    sigma2 = 1e-4
    r = rng(16).normal(0, math.sqrt(sigma2), 50_000)
    fit = Har(H).fit(r)
    for i, h in enumerate(H):
        b0, bd, bw, bm = fit.coefs[i]
        assert b0 + (bd + bw + bm) * sigma2 == pytest.approx(h * sigma2, rel=0.02)
        assert abs(bd) + abs(bw) + abs(bm) < 0.25 * h


def test_har_forecasts_are_unbiased_on_garch_data() -> None:
    r, _ = simulate_garch(GarchSpec(nu=None), 20_000, rng(17))
    fit = Har((22,)).fit(r[:10_000])
    f = fit.forecast(r, 10_000, (22,))[:-22, 0]
    target = np.array([np.sum(r[o + 1 : o + 23] ** 2) for o in range(10_000, r.size - 22)])
    assert f.mean() == pytest.approx(target.mean(), rel=0.05)


def test_har_floors_negative_forecasts_and_says_so(caplog: pytest.LogCaptureFixture) -> None:
    r, _ = simulate_garch(GarchSpec(), 400, rng(18))
    fit = FittedHar(Har((1,)), np.array([[-1.0, 0.0, 0.0, 0.0]]), 1e-4)
    with caplog.at_level(logging.WARNING):
        got = fit.forecast(r, 30, (1,))
    assert np.all(got == pytest.approx(0.01 * 1e-4))
    assert "below the floor" in caplog.text


def test_har_refuses_horizons_it_was_not_fitted_on() -> None:
    r, _ = simulate_garch(GarchSpec(), 800, rng(19))
    with pytest.raises(InvalidParameterError):
        Har((1, 5)).fit(r).forecast(r, 100, (22,))


# ---------------------------------------------------------------- all models


def test_core_models_are_the_agreed_nine() -> None:
    names = [m.name for m in core_models()]
    assert names == ["GARCH-N", "GARCH-t", "GJR-N", "GJR-t", "EGARCH-N", "EGARCH-t",
                     "HAR", "EWMA", "Roll21"]  # fmt: skip


@pytest.fixture(scope="module")
def gjr_returns() -> np.ndarray:
    return simulate_garch(GJR, 1500, rng(20))[0]


@pytest.mark.parametrize("model", core_models(), ids=lambda m: m.name)
def test_forecasts_use_no_data_after_their_origin(model, gjr_returns) -> None:  # type: ignore[no-untyped-def]
    r = gjr_returns
    fit = model.fit(r[:1000])
    full = fit.forecast(r, 1000, H)
    for cut in (1000, 1137, 1499):
        part = fit.forecast(r[: cut + 1], 1000, H)
        np.testing.assert_allclose(part, full[: cut - 999], rtol=1e-12)


@pytest.mark.parametrize("model", core_models(), ids=lambda m: m.name)
def test_forecasts_are_positive_and_grow_with_horizon(model, gjr_returns) -> None:  # type: ignore[no-untyped-def]
    r = gjr_returns
    f = model.fit(r[:1000]).forecast(r, 1000, H)
    assert f.shape == (500, 3)
    assert (f > 0).all()
    assert (np.diff(f, axis=1) > 0).all()


@pytest.mark.parametrize("model", core_models(), ids=lambda m: m.name)
def test_every_model_rejects_bad_returns(model) -> None:  # type: ignore[no-untyped-def]
    good = simulate_garch(GarchSpec(), 1000, rng(21))[0]
    with_nan = good.copy()
    with_nan[5] = np.nan
    with pytest.raises(MissingValuesError):
        model.fit(with_nan)
    with pytest.raises(InvalidParameterError):
        model.fit(np.zeros(1000))
    with pytest.raises(InvalidParameterError):
        model.fit(good.reshape(2, 500))
    fit = model.fit(good)
    for bad in ((), (0,), (5, 1), (1, 1)):
        with pytest.raises(InvalidParameterError):
            fit.forecast(good, 900, bad)
    with pytest.raises(InvalidParameterError):
        fit.forecast(good, 1000, (1,))


# ---------------------------------------------------------------- boundary fits


class _FakeResult:
    def __init__(self, params: list[float], flag: int) -> None:
        self.params = np.array(params)
        self.convergence_flag = flag
        self.loglikelihood = 0.0


class _FakeSpec:
    def __init__(self, res: _FakeResult) -> None:
        self.res = res

    def fit(self, **_: object) -> _FakeResult:
        return self.res


@pytest.mark.parametrize(
    ("params", "accepted"),
    [([0.001, 0.0645, 0.9355, 5.4], True), ([0.02, 0.05, 0.90, 5.4], False)],
)
def test_flag_8_on_the_boundary_is_accepted_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, params: list[float], accepted: bool
) -> None:
    import quant_research.vol.garch as g
    from quant_research.vol import VolatilityEstimationError

    monkeypatch.setattr(g, "_arch_spec", lambda *a: _FakeSpec(_FakeResult(params, 8)))
    r = simulate_garch(GarchSpec(), 500, rng(30))[0]
    with pytest.raises(VolatilityEstimationError):
        Garch("garch", "t").fit(r)  # the registered rule: any flag is a failure
    lenient = Garch("garch", "t", accept_boundary=True)
    if accepted:
        assert lenient.fit(r).persistence == pytest.approx(1.0)
    else:
        with pytest.raises(VolatilityEstimationError):
            lenient.fit(r)
