"""Known answers for the Pillar 9 risk measures (step 9.1)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from quant_research.errors import EmptySeriesError, InvalidParameterError, MissingValuesError
from quant_research.risk import var as p5
from quant_research.risk.base import RefitRecord, RiskForecast, RiskModelError
from quant_research.risk.closed_form import (
    normal_es,
    normal_var,
    sample_var_es,
    t_es,
    t_var,
)
from quant_research.risk.evt import GpdTail, fit_gpd_tail
from quant_research.risk.measures import (
    EwmaNormal,
    FilteredHistorical,
    GarchEvt,
    GarchParametric,
    HistoricalSimulation,
    MonteCarloGarch,
    standardised_residuals,
)
from quant_research.vol.base import VolatilityEstimationError
from quant_research.vol.garch import Garch
from quant_research.vol.simulate import GarchSpec, oracle, simulate_garch

SPEC = GarchSpec(kind="garch", omega=2e-6, alpha=0.08, beta=0.90, nu=6.0)


@pytest.fixture(scope="module")
def garch_t_path() -> tuple[np.ndarray, np.ndarray]:
    return simulate_garch(SPEC, 3000, np.random.default_rng(7))


# ------------------------------------------------------------------ closed forms


def test_normal_known_values() -> None:
    assert normal_var(0.99) == pytest.approx(2.326348, abs=1e-6)
    assert normal_es(0.975) == pytest.approx(2.337803, abs=1e-6)
    # the reason FRTB picked 97.5% ES: about the same size as 99% VaR for a normal
    assert abs(normal_es(0.975) - normal_var(0.99)) < 0.02


@pytest.mark.parametrize("nu", [3.0, 5.0, 10.0])
@pytest.mark.parametrize("level", [0.975, 0.99])
def test_t_es_matches_numerical_integration(nu: float, level: float) -> None:
    s = math.sqrt((nu - 2.0) / nu)
    q = stats.t.ppf(level, nu)
    tail = integrate.quad(lambda x: x * stats.t.pdf(x, nu), q, np.inf)[0] / (1 - level)
    assert t_es(level, nu) == pytest.approx(tail * s, rel=1e-8)
    assert t_var(level, nu) == pytest.approx(q * s, rel=1e-12)


def test_t_tends_to_normal_for_large_nu() -> None:
    assert t_var(0.99, 1e6) == pytest.approx(normal_var(0.99), rel=1e-5)
    assert t_es(0.975, 1e6) == pytest.approx(normal_es(0.975), rel=1e-5)


def test_unit_variance_t_has_thinner_centre_and_fatter_far_tail() -> None:
    # scaled to unit variance, a t sits inside the normal at 95% but outside it far out
    assert t_var(0.95, 4.0) < normal_var(0.95)
    assert t_var(0.9999, 4.0) > normal_var(0.9999)


def test_monte_carlo_var_converges_to_analytic_normal() -> None:
    """Error of the simulated 99% VaR shrinks like 1 / sqrt(n) towards the closed form."""
    exact = normal_var(0.99)
    err = {}
    for n in (10_000, 100_000, 1_000_000):
        errs = [abs(sample_var_es(np.random.default_rng(s).standard_normal(n), 0.99)[0] - exact)
                for s in range(8)]  # fmt: skip
        err[n] = float(np.mean(errs))
    assert err[1_000_000] < err[100_000] < err[10_000]
    assert err[1_000_000] < 0.005
    v, e = sample_var_es(np.random.default_rng(99).standard_normal(1_000_000), 0.975)
    assert e == pytest.approx(normal_es(0.975), abs=0.01)


def test_closed_form_rejects_bad_inputs() -> None:
    for bad in (0.5, 1.0, 1.2, -0.1):
        with pytest.raises(InvalidParameterError):
            normal_var(bad)
    for nu in (2.0, 1.5, math.inf, math.nan):
        with pytest.raises(InvalidParameterError):
            t_es(0.99, nu)
    with pytest.raises(EmptySeriesError):
        sample_var_es(np.array([]), 0.99)
    with pytest.raises(MissingValuesError):
        sample_var_es(np.array([0.1, np.nan]), 0.99)


# ------------------------------------------------------------------ EVT


@pytest.mark.parametrize("alpha", [3.0, 4.0])
def test_gpd_recovers_pareto_shape_and_tail(alpha: float) -> None:
    """A Pareto tail P(Y > y) = y^-alpha has xi = 1 / alpha and known VaR and ES."""
    y = np.random.default_rng(3).pareto(alpha, 400_000) + 1.0
    tail = fit_gpd_tail(y, tail_share=0.05)
    assert tail.xi == pytest.approx(1.0 / alpha, abs=0.03)
    level = 0.999
    true_var = (1 - level) ** (-1.0 / alpha)
    assert tail.var(level) == pytest.approx(true_var, rel=0.03)
    assert tail.es(level) == pytest.approx(alpha / (alpha - 1.0) * true_var, rel=0.05)


def test_gpd_on_normal_tail_gives_a_small_shape() -> None:
    tail = fit_gpd_tail(np.random.default_rng(4).standard_normal(400_000), tail_share=0.05)
    # normal tails are in the Gumbel domain (xi = 0), but at any finite threshold the fitted
    # shape is slightly negative: the approach to the limit is very slow
    assert -0.2 < tail.xi < 0.02
    assert tail.var(0.999) == pytest.approx(normal_var(0.999), rel=0.02)


def test_gpd_exponential_limit_is_continuous() -> None:
    a = GpdTail(1.0, 1e-9, 0.5, 100, 1000)
    b = GpdTail(1.0, 1e-6, 0.5, 100, 1000)
    assert a.var(0.995) == pytest.approx(b.var(0.995), rel=1e-5)
    assert a.es(0.995) == pytest.approx(a.var(0.995) + 0.5, rel=1e-6)


def test_gpd_fails_loudly() -> None:
    with pytest.raises(RiskModelError):
        GpdTail(1.0, 1.2, 0.5, 100, 1000).es(0.99)
    with pytest.raises(InvalidParameterError):
        GpdTail(1.0, 0.2, 0.5, 100, 1000).var(0.85)  # not in the fitted 10% tail
    with pytest.raises(EmptySeriesError):
        fit_gpd_tail(np.random.default_rng(0).standard_normal(200), 0.1)
    with pytest.raises(InvalidParameterError):
        GpdTail(1.0, 0.2, -0.5, 100, 1000)


# ------------------------------------------------------------------ measures


def test_historical_and_ewma_match_pillar5_functions(garch_t_path) -> None:
    r, _ = garch_t_path
    hs = HistoricalSimulation(250).forecast(r, 250)
    np.testing.assert_allclose(hs.var99, p5.historical_var(r, 0.99, 250)[250:], rtol=0, atol=0)
    ew = EwmaNormal(0.94, 250).forecast(r, 250)
    np.testing.assert_allclose(ew.var99, p5.ewma_normal_var(r, 0.99, 0.94, 250)[250:], rtol=1e-14)


def test_standardised_residuals_are_aligned_with_the_true_shocks(garch_t_path) -> None:
    """The FHS off-by-one check: with the true parameters the residuals are the true z."""
    r, s2 = garch_t_path
    z = standardised_residuals(oracle(SPEC), r)
    true_z = (r / np.sqrt(s2))[1:]
    np.testing.assert_allclose(z[500:], true_z[500:], rtol=1e-6)


ALL = [
    HistoricalSimulation(250),
    EwmaNormal(),
    GarchParametric(refit_every=250),
    FilteredHistorical(refit_every=250),
    GarchEvt(refit_every=250),
    MonteCarloGarch(refit_every=250, simulations=20_000),
]


@pytest.mark.parametrize("measure", ALL, ids=lambda m: m.name)
def test_no_look_ahead(measure, garch_t_path) -> None:
    """Cutting the series after a day must not change any earlier forecast."""
    r, _ = garch_t_path
    full = measure.forecast(r[:1700], 1000)
    cut = measure.forecast(r[:1420], 1000)
    for a in ("var99", "var975", "es975"):
        np.testing.assert_allclose(getattr(cut, a), getattr(full, a)[: len(cut)], rtol=1e-12)


@pytest.mark.parametrize("measure", ALL, ids=lambda m: m.name)
def test_forecasts_are_positive_and_ordered(measure, garch_t_path) -> None:
    r, _ = garch_t_path
    f = measure.forecast(r[:1500], 1000)
    assert len(f) == 500 and np.isfinite(f.var99).all()
    assert (f.var975 > 0).all() and (f.var99 > f.var975).all() and (f.es975 >= f.var975).all()
    assert f.realised(r[:1500]).size == 500


def test_garch_t_breach_rate_close_to_one_percent(garch_t_path) -> None:
    r, _ = garch_t_path
    f = GarchParametric(refit_every=500).forecast(r, 1000)
    hits = int((f.realised(r) < -f.var99).sum())
    assert p5.kupiec_pof(hits, len(f), 0.99)["p_value"] > 0.01
    assert 8 <= hits <= 35  # 20 expected in 2,000 days


def test_monte_carlo_agrees_with_parametric(garch_t_path) -> None:
    r, _ = garch_t_path
    par = GarchParametric(refit_every=1000).forecast(r, 1000)
    mc = MonteCarloGarch(refit_every=1000, simulations=400_000).forecast(r, 1000)
    np.testing.assert_allclose(mc.var99, par.var99, rtol=0.015)
    np.testing.assert_allclose(mc.es975, par.es975, rtol=0.015)


def test_evt_and_fhs_close_to_truth_on_long_sample() -> None:
    """On 20,000 GARCH-t days the residual-based multiples approach the true t multiples."""
    r, _ = simulate_garch(SPEC, 20_001, np.random.default_rng(11))
    fitted = Garch("garch", "t").fit(r[:20_000])
    z = standardised_residuals(fitted, r[:20_000])
    tail = fit_gpd_tail(-z, 0.10)
    assert tail.var(0.99) == pytest.approx(t_var(0.99, 6.0), rel=0.05)
    assert tail.es(0.975) == pytest.approx(t_es(0.975, 6.0), rel=0.05)
    assert sample_var_es(z, 0.99)[0] == pytest.approx(t_var(0.99, 6.0), rel=0.05)


def test_failed_refit_keeps_previous_fit(garch_t_path, monkeypatch, caplog) -> None:
    r, _ = garch_t_path
    real_fit = Garch.fit
    calls = {"n": 0}

    def flaky(self: Garch, returns: np.ndarray):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 2:
            raise VolatilityEstimationError("simulated failure")
        return real_fit(self, returns)

    monkeypatch.setattr(Garch, "fit", flaky)
    f = GarchParametric(refit_every=100).forecast(r[:1300], 1000)
    assert f.failed_refits == 1 and f.refits[1] == RefitRecord(
        1100, 1100, True, "simulated failure"
    )
    assert np.isfinite(f.var99).all()
    assert "keeping the previous fit" in caplog.text


def test_failed_first_refit_leaves_that_block_empty(garch_t_path, monkeypatch) -> None:
    r, _ = garch_t_path
    real_fit = Garch.fit
    calls = {"n": 0}

    def first_fails(self: Garch, returns: np.ndarray):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise VolatilityEstimationError("simulated failure")
        return real_fit(self, returns)

    monkeypatch.setattr(Garch, "fit", first_fails)
    f = GarchParametric(refit_every=100).forecast(r[:1300], 1000)
    assert np.isnan(f.var99[:100]).all() and np.isfinite(f.var99[100:]).all()


def test_measures_fail_loudly_on_bad_input(garch_t_path) -> None:
    r, _ = garch_t_path
    bad = r[:600].copy()
    bad[10] = np.nan
    with pytest.raises(MissingValuesError):
        HistoricalSimulation().forecast(bad, 300)
    with pytest.raises(InvalidParameterError):
        HistoricalSimulation(250).forecast(r[:600], 100)  # not enough history
    with pytest.raises(InvalidParameterError):
        EwmaNormal(lam=1.0)
    with pytest.raises(InvalidParameterError):
        GarchEvt(tail_share=0.005)
    with pytest.raises(RiskModelError):
        RiskForecast(0, np.ones(2), np.ones(2), np.array([1.0, 0.5]))
