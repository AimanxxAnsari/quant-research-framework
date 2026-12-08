"""The simulated futures market against its own closed forms and theoretical moments."""

from datetime import date

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError
from quant_research.futures.simulate import (
    CRUDE,
    GAS,
    MarketSpec,
    SchwartzSmith,
    Season,
    log_futures,
    simulate_market,
    simulate_states,
    step_covariance,
)

P = SchwartzSmith()


def test_futures_price_is_the_risk_neutral_expected_spot() -> None:
    # F(0, T) = E*[S_T]: simulate the spot at T under the risk-neutral measure, many paths
    rng = np.random.default_rng(1)
    tau, chi0, xi0, n = 1.5, 0.2, np.log(70.0), 40_000
    cov = step_covariance(P, tau)
    shocks = rng.multivariate_normal(np.zeros(2), cov, n)
    chi_bar = -P.lambda_chi / P.kappa
    chi_t = chi_bar + (chi0 - chi_bar) * np.exp(-P.kappa * tau) + shocks[:, 0]
    xi_t = xi0 + P.mu_xi_star * tau + shocks[:, 1]
    spot = np.exp(chi_t + xi_t)
    f = np.exp(log_futures(P, np.array(chi0), np.array(xi0), np.array(tau), np.array(0.0)))
    stderr = spot.std() / np.sqrt(n)
    assert abs(spot.mean() - f) < 4 * stderr


def test_exact_simulation_matches_theory() -> None:
    rng = np.random.default_rng(2)
    dt = 1 / 252
    x = simulate_states(P, np.full(200_000, dt), 0.0, 4.0, rng)
    chi, dxi = x[:, 0], np.diff(x[:, 1])
    phi = np.exp(-P.kappa * dt)
    ar1 = np.corrcoef(chi[:-1], chi[1:])[0, 1]
    assert abs(ar1 - phi) < 4 * np.sqrt((1 - phi**2) / len(chi))  # four standard errors
    assert chi.var() == pytest.approx(P.sigma_chi**2 / (2 * P.kappa), rel=0.1)
    assert dxi.std() == pytest.approx(P.sigma_xi * np.sqrt(dt), rel=0.01)
    shocks = np.column_stack([chi[1:] - chi[:-1] * np.exp(-P.kappa * dt), dxi - P.mu_xi * dt])
    expected = step_covariance(P, dt)
    rho_hat = np.corrcoef(shocks.T)[0, 1]
    assert rho_hat == pytest.approx(
        expected[0, 1] / np.sqrt(expected[0, 0] * expected[1, 1]), abs=0.01
    )


def test_long_dated_futures_lose_the_short_term_factor() -> None:
    lo, hi = (
        log_futures(P, np.array(c), np.array(4.0), np.array(30.0), np.array(0.0)) for c in (-1, 1)
    )
    assert hi - lo == pytest.approx(0.0, abs=1e-12)  # exp(-kappa * 30) is about 4e-20
    near_lo, near_hi = (log_futures(P, np.array(c), np.array(4.0), np.array(0.0), np.array(0.0))
                        for c in (-1, 1))  # fmt: skip
    assert near_hi - near_lo == pytest.approx(2.0)


def test_simulated_market_is_seeded_and_consistent() -> None:
    spec = MarketSpec("CL", P, start=date(2023, 1, 3), end=date(2023, 3, 31))
    a, b = simulate_market(spec), simulate_market(spec)
    assert a.futures.equals(b.futures)
    f = a.futures
    assert (f.groupby("date")["position"].max() == 12).all()
    assert (f["price"] > 0).all() and (f["tau"] >= 0).all()
    # each date's front contract is the nearest one still trading
    front = f[f["position"] == 1]
    assert (front["last_trade"] >= front["date"].dt.date).all()


def test_gas_curve_is_higher_for_winter_delivery() -> None:
    m = simulate_market(MarketSpec("NG", GAS.params, GAS.season, start=date(2024, 6, 3),
                                   end=date(2024, 6, 3), spot0=3.0))  # fmt: skip
    curve = m.futures.set_index("delivery")["price"]
    winter = curve[[d.month in (12, 1, 2) for d in curve.index]].mean()
    summer = curve[[d.month in (6, 7, 8) for d in curve.index]].mean()
    assert winter > summer


def test_inventory_is_low_when_the_market_is_tight() -> None:
    m = simulate_market(MarketSpec("CL", P, start=date(2015, 1, 2), end=date(2019, 12, 31)))
    assert np.corrcoef(m.states["chi"], np.log(m.states["inventory"]))[0, 1] < -0.9


def test_bad_parameters_fail_loudly() -> None:
    with pytest.raises(InvalidParameterError):
        SchwartzSmith(kappa=0)
    with pytest.raises(InvalidParameterError):
        SchwartzSmith(rho=1.5)
    with pytest.raises(InvalidParameterError):
        Season(peak_month=13)
    with pytest.raises(InvalidParameterError):
        simulate_states(P, np.array([0.0]), 0.0, 0.0, np.random.default_rng(0))
    assert CRUDE.root == "CL" and GAS.season.amplitude > 0
