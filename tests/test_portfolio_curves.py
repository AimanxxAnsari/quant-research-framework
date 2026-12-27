"""Pillar 10 curves: GSW known answer, Nelson-Siegel(-Svensson) fits, curve PCA on simulation.

GSW fixture: three rows of the Federal Reserve Board's "The U.S. Treasury Yield Curve: 1961 to
the Present" (Gurkaynak, Sack and Wright 2007, Journal of Monetary Economics 54(8)), file
feds200628.csv from federalreserve.gov, downloaded 2026-12-25. Board website content is public
domain unless otherwise indicated; cited here as the source. The file notes it is a staff
research product, not an official statistical release, and may be revised. Only the published
parameters and the published yields they imply are used: the test checks a formula, not a
statistic of the data. Yields are stored to about 4 decimals, hence the tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.pairs.simulate import CurveSpec, simulate_curve
from quant_research.portfolio import curves as cu
from quant_research.portfolio.curve_pca import fit_curve_pca, pca_scores

ZERO_N = (1, 2, 5, 7, 10, 20, 30)
PAR_N = (1, 2, 5, 10, 30)
# date: (BETA0..BETA3, TAU1, TAU2), SVENY at ZERO_N, SVENPY at PAR_N (percent)
GSW = {
    "2008-12-31": (
        (5.07120959064942e-09, 0.389962328701653, -151.029632912729, 158.917614958738,
         4.48140700470029, 4.74188682908545),
        (0.3850, 0.5713, 1.5568, 2.1988, 2.8791, 3.1587, 2.5021),
        (0.3853, 0.5714, 1.5416, 2.7775, 2.6269),
    ),
    "2015-06-30": (
        (5.22091631375372, -5.01293364762447, -4.63807275879222, -4.93427962601552,
         1.52292642407947, 9.99492289893037),
        (0.3197, 0.6633, 1.6751, 2.0906, 2.4556, 3.0206, 3.4141),
        (0.3198, 0.6630, 1.6600, 2.4040, 3.1982),
    ),
    "2023-06-30": (
        (4.2884540973602, -0.957177550231468, 5.79915396092919, -2.20774161525932,
         0.398368798662537, 4.60614066616967),
        (5.3818, 4.8475, 4.0729, 3.9121, 3.8322, 3.9118, 4.0176),
        (5.4535, 4.9211, 4.1540, 3.9109, 4.0212),
    ),
}  # fmt: skip


@pytest.mark.parametrize("date", sorted(GSW))
def test_gsw_parameters_rebuild_published_zero_and_par_yields(date: str) -> None:
    params, zero, par = GSW[date]
    p = cu.CurveParams(*params)
    np.testing.assert_allclose(cu.zero_yields(p, ZERO_N), zero, atol=5e-4)
    np.testing.assert_allclose(cu.par_yields(p, PAR_N), par, atol=5e-4)


def test_flat_curve_known_answers() -> None:
    p = cu.CurveParams(5.0, 0.0, 0.0)
    np.testing.assert_allclose(cu.zero_yields(p, [0.25, 3, 30]), 5.0)
    np.testing.assert_allclose(cu.discount(p, [2.0]), np.exp(-0.1))
    # semiannual par yield on a flat 5% continuous curve is 2 (e^{0.025} - 1)
    np.testing.assert_allclose(cu.par_yields(p, [1, 10]), 200 * np.expm1(0.025), rtol=1e-12)


def test_short_end_limit_and_long_end_limit() -> None:
    p = cu.CurveParams(4.0, -2.0, 1.0, 0.5, 1.5, 8.0)
    # y(0) = b0 + b1, y(inf) = b0
    assert cu.zero_yields(p, [1e-8])[0] == pytest.approx(2.0, abs=1e-6)
    assert cu.zero_yields(p, [1e5])[0] == pytest.approx(4.0, abs=1e-3)


TENORS = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)


def test_fixed_decay_ols_recovers_betas_exactly() -> None:
    true = cu.CurveParams(4.5, -1.5, 2.0)
    fit = cu.fit_fixed(TENORS, cu.zero_yields(true, TENORS))
    np.testing.assert_allclose(fit.params.betas[:3], true.betas[:3], atol=1e-10)
    assert fit.rmse < 1e-10


def test_nelson_siegel_recovers_the_decay() -> None:
    true = cu.CurveParams(4.5, -1.5, 2.0, tau1=2.3)
    fit = cu.fit_nelson_siegel(TENORS, cu.zero_yields(true, TENORS))
    assert fit.params.tau1 == pytest.approx(2.3, rel=1e-5)
    assert fit.rmse < 1e-8


def test_svensson_fit_reproduces_yields_and_identified_parameters() -> None:
    true = cu.CurveParams(5.2, -5.0, -4.6, -4.9, 1.5, 10.0)
    y = cu.zero_yields(true, TENORS)
    fit = cu.fit_svensson(TENORS, y)
    assert fit.rmse < 1e-6
    np.testing.assert_allclose(fit.params.betas, true.betas, atol=1e-3)
    # with 1bp noise the fitted curve stays within 2bp of the truth at every tenor
    noisy = y + np.random.default_rng(0).normal(0, 0.01, len(y))
    fit2 = cu.fit_svensson(TENORS, noisy)
    assert np.abs(cu.zero_yields(fit2.params, TENORS) - y).max() < 0.02


def test_svensson_fit_to_par_yields() -> None:
    true = cu.CurveParams(4.3, -1.0, 2.0, -1.5, 1.2, 6.0)
    tenors = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)
    par = cu.par_yields(true, tenors)
    fit = cu.fit_svensson_par(tenors, par)
    assert fit.rmse < 1e-6
    grid = np.linspace(0.5, 30, 60)
    assert np.abs(cu.zero_yields(fit.params, grid) - cu.zero_yields(true, grid)).max() < 1e-3
    # fitting par quotes as if they were zero yields is off by more than the par fit
    naive = cu.fit_svensson(tenors, par)
    assert np.abs(cu.zero_yields(naive.params, grid) - cu.zero_yields(true, grid)).max() > 1e-3


def test_curve_inputs_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        cu.CurveParams(1.0, 0.0, 0.0, tau1=-1.0)
    with pytest.raises(InvalidParameterError):
        cu.CurveParams(1.0, 0.0, 0.0, b3=1.0)
    with pytest.raises(MisalignedDataError):
        cu.fit_fixed(TENORS, [1.0, 2.0])
    with pytest.raises(InvalidParameterError):
        cu.par_yields(cu.CurveParams(4.0, 0.0, 0.0), [1.3])


def test_curve_pca_on_simulated_nelson_siegel_curves() -> None:
    spec = CurveSpec()
    path = simulate_curve(spec, np.random.default_rng(3))
    fit = fit_curve_pca(path.yields, k=3)
    assert fit.explained.sum() > 0.95
    level = fit.loadings[:, 0]
    assert (level > 0).all()  # first factor moves every tenor the same way
    slope = fit.loadings[:, 1]
    assert np.sign(slope[0]) != np.sign(slope[-1])  # second factor tilts the curve
    scores = pca_scores(path.yields, fit)
    corr = np.corrcoef(scores[:, 0], path.factors[:, 0])[0, 1]
    assert abs(corr) > 0.9  # the first score tracks the simulated level factor


def test_par_yields_refuse_parameters_with_no_finite_curve() -> None:
    # a level of 1e5 percent sends the 30-year discount factor to zero
    p = cu.CurveParams(1e5, 0.0, 0.0, 0.0, 1.0, 5.0)
    with pytest.raises(InvalidParameterError, match="discount factor"):
        cu.par_yields(p, [0.25, 30.0])


def test_svensson_par_fit_survives_a_steep_short_end() -> None:
    # a near-zero short end under a steep curve, like 2011 to 2015, still fits cleanly
    n = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20.0])
    p = cu.CurveParams(4.0, -3.98, -2.0, 3.0, 0.8, 6.0)
    y = cu.par_yields(p, n)
    fit = cu.fit_svensson_par(n, y)
    assert fit.rmse < 0.01
