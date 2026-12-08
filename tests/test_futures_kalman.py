"""Schwartz-Smith Kalman filter: the likelihood peaks near the truth and MLE recovers it."""

from dataclasses import replace
from datetime import date

import pytest

from quant_research.errors import InvalidParameterError, MissingValuesError
from quant_research.futures.kalman import NAMES, add_noise, fit, log_likelihood, panel
from quant_research.futures.simulate import CRUDE, GAS, MarketSpec, simulate_market

SIGMA_E = 0.005


@pytest.fixture(scope="module")
def crude_panel():
    spec = MarketSpec("CL", CRUDE.params, start=date(2010, 1, 4), end=date(2024, 12, 31))
    return add_noise(panel(simulate_market(spec).futures), SIGMA_E, seed=7)


def test_likelihood_prefers_the_true_parameters(crude_panel) -> None:
    truth = log_likelihood(CRUDE.params, SIGMA_E, crude_panel)
    for k, v in {"kappa": 0.7, "sigma_chi": 0.5, "rho": -0.3}.items():
        assert log_likelihood(replace(CRUDE.params, **{k: v}), SIGMA_E, crude_panel) < truth


def test_seasonal_likelihood_needs_the_season() -> None:
    spec = MarketSpec("NG", GAS.params, GAS.season, start=date(2020, 1, 2), end=date(2022, 12, 30),
                      spot0=3.0)  # fmt: skip
    data = add_noise(panel(simulate_market(spec).futures), SIGMA_E, seed=3)
    assert log_likelihood(GAS.params, SIGMA_E, data, GAS.season) > log_likelihood(
        GAS.params, SIGMA_E, data
    )


def test_maximum_likelihood_recovers_every_parameter(crude_panel) -> None:
    start = replace(CRUDE.params, kappa=1.0, sigma_chi=0.2, sigma_xi=0.2, rho=0.0,
                    lambda_chi=0.0, mu_xi=0.0, mu_xi_star=0.0)  # fmt: skip
    f = fit(crude_panel, start, 0.01)
    assert f.converged
    true = {**{k: getattr(CRUDE.params, k) for k in NAMES[:-1]}, "sigma_e": SIGMA_E}
    for k in NAMES:
        est = f.sigma_e if k == "sigma_e" else getattr(f.params, k)
        assert abs(est - true[k]) < 4 * f.stderr[k], k
    # the drift is the hardest parameter to pin down, as Schwartz and Smith found
    assert f.stderr["mu_xi"] > 10 * f.stderr["mu_xi_star"]


def test_bad_input_fails_loudly(crude_panel) -> None:
    with pytest.raises(InvalidParameterError):
        log_likelihood(CRUDE.params, 0.0, crude_panel)
    spec = MarketSpec("CL", CRUDE.params, start=date(2024, 1, 2), end=date(2024, 1, 31))
    with pytest.raises(MissingValuesError):
        panel(simulate_market(spec).futures, positions=(1, 13))
    with pytest.raises(InvalidParameterError):
        panel(simulate_market(spec).futures, every=0)
