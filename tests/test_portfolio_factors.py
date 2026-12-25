"""Pillar 10 factors on simulated data: curve level/slope/curvature, FX dollar and carry,
exposures and the factor-model covariance. No real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import MisalignedDataError, MissingValuesError
from quant_research.pairs.simulate import CurveSpec, simulate_curve
from quant_research.portfolio import factors as fa
from quant_research.portfolio.curves import CurveParams, zero_yields
from quant_research.portfolio.errors import NotPositiveSemidefiniteError
from quant_research.trend.simulate import CarryPath, CarrySpec, simulate_carry

TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0)


def _curves(params: list[CurveParams]) -> pd.DataFrame:
    return pd.DataFrame([zero_yields(p, TENORS) for p in params], columns=list(TENORS))


def test_empirical_factors_on_flat_and_shifted_curves() -> None:
    y = _curves([CurveParams(3.0, 0.0, 0.0), CurveParams(4.0, 0.0, 0.0)])
    f = fa.empirical_curve_factors(y)
    np.testing.assert_allclose(f["level"], [3.0, 4.0])
    np.testing.assert_allclose(f[["slope", "curvature"]], 0.0, atol=1e-12)
    steep = fa.empirical_curve_factors(_curves([CurveParams(4.0, -2.0, 0.0)]))
    assert steep["slope"].iloc[0] > 0  # short end below the long end
    with pytest.raises(MisalignedDataError):
        fa.empirical_curve_factors(y.drop(columns=[2.0]))


def test_nelson_siegel_factors_recover_simulated_betas() -> None:
    spec = CurveSpec()
    path = simulate_curve(spec, np.random.default_rng(0))
    # the noise-free curve is the simulated yields minus the measurement noise
    y = pd.DataFrame(path.yields - path.noise, columns=list(spec.tenors))
    f = fa.nelson_siegel_factors(y, tau=1.0 / spec.lam)
    np.testing.assert_allclose(f.to_numpy(), path.factors, atol=1e-9)
    noisy = simulate_curve(CurveSpec(), np.random.default_rng(1))
    fn = fa.nelson_siegel_factors(pd.DataFrame(noisy.yields, columns=list(spec.tenors)),
                                  tau=1.0 / spec.lam)  # fmt: skip
    assert np.corrcoef(fn["level"], noisy.factors[:, 0])[0, 1] > 0.99


def _carry_market(slope: float, own_vol: float, dollar_vol: float,
                  seed: int) -> tuple[CarryPath, pd.DataFrame]:  # fmt: skip
    spec = CarrySpec(slope=slope, own_vol=own_vol, dollar_vol=dollar_vol, months=480)
    path = simulate_carry(spec, np.random.default_rng(seed))
    rx = fa.currency_excess_returns(path.log_price, path.differentials, path.year_fraction)
    return path, rx


def test_carry_and_dollar_factors_equal_the_rate_terms_without_noise() -> None:
    # no shocks and b = 0: carry is exactly the top-minus-bottom differential times the year
    # fraction, dollar exactly the average differential, both earned one period later
    path, rx = _carry_market(slope=0.0, own_vol=0.0, dollar_vol=0.0, seed=2)
    f = fa.fx_factors(rx, path.differentials)
    d, tau = path.differentials, path.year_fraction
    srt = np.sort(d.to_numpy(), axis=1)
    spread = pd.Series((srt[:, -3:].mean(axis=1) - srt[:, :3].mean(axis=1)), index=d.index)
    np.testing.assert_allclose(f["carry"], (spread * tau / 100).shift(1).iloc[1:], atol=1e-14)
    np.testing.assert_allclose(f["dollar"], (d.mean(axis=1) * tau / 100).shift(1).iloc[1:],
                               atol=1e-14)  # fmt: skip


def test_carry_factor_is_free_of_the_dollar_shock() -> None:
    # parity holds and only a common dollar shock moves prices: it passes one for one into
    # the dollar factor and cancels exactly in the long-short carry factor
    path, rx = _carry_market(slope=1.0, own_vol=0.0, dollar_vol=0.02, seed=3)
    f = fa.fx_factors(rx, path.differentials)
    np.testing.assert_allclose(f["carry"], 0.0, atol=1e-14)
    assert f["dollar"].std() == pytest.approx(0.02, rel=0.1)


def test_carry_premium_appears_only_when_parity_fails() -> None:
    p0, rx0 = _carry_market(slope=0.0, own_vol=0.025, dollar_vol=0.02, seed=4)
    p1, rx1 = _carry_market(slope=1.0, own_vol=0.025, dollar_vol=0.02, seed=4)
    f0, f1 = fa.fx_factors(rx0, p0.differentials), fa.fx_factors(rx1, p1.differentials)
    se1 = f1["carry"].std() / np.sqrt(len(f1))
    se0 = f0["carry"].std() / np.sqrt(len(f0))
    assert abs(f1["carry"].mean()) < 3 * se1  # uncovered parity: no premium
    assert f0["carry"].mean() > 3 * se0  # b = 0: a premium of several standard errors


def test_signal_dates_must_match() -> None:
    path, rx = _carry_market(slope=0.0, own_vol=0.01, dollar_vol=0.01, seed=5)
    with pytest.raises(MisalignedDataError):
        fa.fx_factors(rx.iloc[1:], path.differentials)


def test_exposures_recover_known_betas() -> None:
    rng = np.random.default_rng(6)
    n = 5000
    f = pd.DataFrame(rng.normal(0, 0.02, (n, 2)), columns=["dollar", "carry"])
    true_b = np.array([[1.0, 0.0], [0.5, 1.5], [-0.3, 0.8]])
    r = pd.DataFrame(f.to_numpy() @ true_b.T + 0.001 + rng.normal(0, 0.01, (n, 3)),
                     columns=["a", "b", "c"])  # fmt: skip
    ex = fa.factor_exposures(r, f, hac_lags=3)
    np.testing.assert_allclose(ex.betas.to_numpy(), true_b, atol=0.03)
    np.testing.assert_allclose(ex.alpha, 0.001, atol=5e-4)
    np.testing.assert_allclose(ex.resid_var, 1e-4, rtol=0.05)
    assert abs(ex.t_stats.loc["a", "carry"]) < 4.0  # true beta is zero


def test_factor_covariance_formula_and_psd() -> None:
    b = np.array([[1.0, 0.2], [0.5, -0.4], [0.0, 1.0]])
    fc = np.array([[0.04, 0.01], [0.01, 0.09]])
    d = np.array([0.01, 0.02, 0.005])
    np.testing.assert_allclose(fa.factor_covariance(b, fc, d), b @ fc @ b.T + np.diag(d))
    with pytest.raises(NotPositiveSemidefiniteError):
        fa.factor_covariance(b, [[0.04, 0.1], [0.1, 0.04]], d)


def test_holding_a_currency_with_no_next_return_fails_loudly() -> None:
    path, rx = _carry_market(slope=0.0, own_vol=0.01, dollar_vol=0.01, seed=7)
    rx.iloc[100, 0] = np.nan  # a held currency loses its return for one period
    with pytest.raises(MissingValuesError):
        fa.fx_factors(rx, path.differentials)
    # eligibility uses only what is known at t: cutting the future leaves past factors alone
    p8, rx8 = _carry_market(0.0, 0.01, 0.01, 8)
    full = fa.fx_factors(rx8, p8.differentials)
    cut = fa.fx_factors(rx8.iloc[:200], p8.differentials.iloc[:200])
    pd.testing.assert_frame_equal(cut, full.iloc[:199])
