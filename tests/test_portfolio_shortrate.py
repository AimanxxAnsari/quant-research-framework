"""Pillar 10 short rates: exact MLE recovery, bond prices against Monte Carlo, input checks."""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError
from quant_research.portfolio import shortrate as sr
from quant_research.portfolio.errors import EstimationError
from quant_research.portfolio.shortrate import (
    ShortRateParams,
    cir_fit,
    cir_loglik,
    cir_simulate,
    standard_errors,
    vasicek_fit,
    vasicek_loglik,
    vasicek_simulate,
)

DT = 1 / 252
VAS = sr.ShortRateParams(kappa=0.5, theta=0.04, sigma=0.01)
CIR = sr.ShortRateParams(kappa=0.6, theta=0.04, sigma=0.08)


def test_vasicek_simulation_has_the_exact_stationary_moments() -> None:
    r = sr.vasicek_simulate(VAS, 0.04, 1 / 12, 200_000, np.random.default_rng(0))
    assert r.mean() == pytest.approx(0.04, abs=5e-4)
    assert r.std() == pytest.approx(VAS.sigma / np.sqrt(2 * VAS.kappa), rel=0.03)


def test_vasicek_mle_recovers_parameters() -> None:
    r = sr.vasicek_simulate(VAS, 0.03, DT, 252 * 200, np.random.default_rng(1))
    fit = sr.vasicek_fit(r, DT)
    # kappa is the hard one: its asymptotic sd is about sqrt(2 kappa / years) = 0.07 here
    assert fit.kappa == pytest.approx(VAS.kappa, abs=3 * np.sqrt(2 * VAS.kappa / 200))
    assert fit.theta == pytest.approx(VAS.theta, abs=0.003)
    assert fit.sigma == pytest.approx(VAS.sigma, rel=0.01)


def test_vasicek_fit_refuses_a_random_walk() -> None:
    r = 0.01 * 1.002 ** np.arange(500)  # explosive: AR coefficient above one
    with pytest.raises(EstimationError):
        sr.vasicek_fit(r, DT)


def test_cir_simulation_mean_and_positivity() -> None:
    assert sr.feller(CIR)
    r = sr.cir_simulate(CIR, 0.04, 1 / 12, 100_000, np.random.default_rng(3))
    assert r.min() > 0
    assert r.mean() == pytest.approx(0.04, abs=5e-4)
    # stationary variance theta sigma^2 / (2 kappa)
    assert r.var() == pytest.approx(0.04 * 0.08**2 / 1.2, rel=0.05)


def test_cir_mle_recovers_parameters() -> None:
    r = sr.cir_simulate(CIR, 0.04, 1 / 52, 52 * 200, np.random.default_rng(4))
    fit = sr.cir_fit(r, 1 / 52)
    assert fit.kappa == pytest.approx(CIR.kappa, rel=0.2)
    assert fit.theta == pytest.approx(CIR.theta, abs=0.004)
    assert fit.sigma == pytest.approx(CIR.sigma, rel=0.02)
    # the true parameters are no better than the fit
    assert sr.cir_loglik(fit, r, 1 / 52) >= sr.cir_loglik(CIR, r, 1 / 52)


def test_cir_loglik_is_stable_at_large_noncentrality() -> None:
    # high rates and a short step make the Bessel argument huge; ive keeps it finite
    p = sr.ShortRateParams(0.3, 0.15, 0.02)
    r = sr.cir_simulate(p, 0.15, 1 / 252, 500, np.random.default_rng(5))
    assert np.isfinite(sr.cir_loglik(p, r, 1 / 252))


@pytest.mark.parametrize(
    ("model", "params", "simulate"),
    [("vasicek", VAS, sr.vasicek_simulate), ("cir", CIR, sr.cir_simulate)],
)
def test_bond_price_closed_form_matches_monte_carlo(model: str, params, simulate) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(6)
    steps, dt, r0 = 5 * 52, 1 / 52, 0.03
    paths = np.array([simulate(params, r0, dt, steps, rng) for _ in range(4000)])
    mc, se = sr.mc_bond_price(paths, dt)
    price = sr.vasicek_bond_price if model == "vasicek" else sr.cir_bond_price
    exact = float(price(params, r0, 5.0))
    assert abs(mc - exact) < 4 * se + 2e-4  # MC error plus trapezoid bias at weekly steps


def test_bond_price_known_limits() -> None:
    for f, p in ((sr.vasicek_bond_price, VAS), (sr.cir_bond_price, CIR)):
        assert float(f(p, 0.05, 0.0)) == pytest.approx(1.0)
        # one day ahead the price is about exp(-r dt)
        assert float(f(p, 0.05, 1 / 365)) == pytest.approx(np.exp(-0.05 / 365), rel=1e-6)
        y = -np.log(f(p, 0.05, np.array([1.0, 10.0, 100.0]))) / np.array([1.0, 10.0, 100.0])
        assert np.all(np.isfinite(y))


def test_vasicek_long_yield_limit() -> None:
    # y(inf) = theta - sigma^2 / (2 kappa^2)
    t = 2000.0
    y = -np.log(float(sr.vasicek_bond_price(VAS, 0.05, t))) / t
    assert y == pytest.approx(VAS.theta - VAS.sigma**2 / (2 * VAS.kappa**2), abs=1e-4)


def test_inputs_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        sr.ShortRateParams(-1.0, 0.04, 0.01)
    with pytest.raises(InvalidParameterError):
        sr.cir_fit(np.r_[np.full(20, 0.01), -0.001], DT)


def test_vasicek_loglik_peaks_at_the_fit() -> None:
    # the closed-form fit is the exact conditional MLE, so the likelihood must be lower nearby
    p = ShortRateParams(0.5, 0.04, 0.01)
    r = vasicek_simulate(p, 0.04, 1 / 12, 600, np.random.default_rng(3))
    fit = vasicek_fit(r, 1 / 12)
    best = vasicek_loglik(fit, r, 1 / 12)
    for dk, dth, ds in [(0.02, 0, 0), (0, 0.002, 0), (0, 0, 0.0005), (-0.02, 0, 0)]:
        near = ShortRateParams(fit.kappa + dk, fit.theta + dth, fit.sigma + ds)
        assert vasicek_loglik(near, r, 1 / 12) < best


def test_standard_errors_match_the_spread_of_estimates() -> None:
    # the information-matrix standard error should match the Monte Carlo spread of the fits
    p = ShortRateParams(1.0, 0.05, 0.02)
    dt, n = 1 / 12, 480
    fits, ses = [], []
    for seed in range(60):
        r = vasicek_simulate(p, 0.05, dt, n, np.random.default_rng(seed))
        f = vasicek_fit(r, dt)
        fits.append([f.kappa, f.theta, f.sigma])
        se = standard_errors(vasicek_loglik, f, r, dt)
        ses.append([se.kappa, se.theta, se.sigma])
    spread = np.std(fits, axis=0, ddof=1)
    avg_se = np.mean(ses, axis=0)
    assert np.allclose(avg_se, spread, rtol=0.35)
    # sigma is estimated from n squared residuals: se close to sigma / sqrt(2 n)
    assert avg_se[2] == pytest.approx(p.sigma / np.sqrt(2 * n), rel=0.15)


def test_cir_standard_errors_are_finite() -> None:
    p = ShortRateParams(0.8, 0.04, 0.05)
    r = cir_simulate(p, 0.04, 1 / 12, 600, np.random.default_rng(5))
    fit = cir_fit(r, 1 / 12)
    se = standard_errors(cir_loglik, fit, r, 1 / 12)
    assert all(np.isfinite([se.kappa, se.theta, se.sigma]))
    assert se.sigma < fit.sigma / 5


def test_standard_errors_refuse_a_point_that_is_not_a_maximum() -> None:
    p = ShortRateParams(0.5, 0.04, 0.01)
    r = vasicek_simulate(p, 0.04, 1 / 12, 300, np.random.default_rng(1))
    # far from the estimate, with sigma tiny, the likelihood is not concave in every direction
    with pytest.raises(EstimationError):
        standard_errors(vasicek_loglik, ShortRateParams(5.0, 0.2, 0.0001), r, 1 / 12)
