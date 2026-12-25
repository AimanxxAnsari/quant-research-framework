"""Known answers for books, copulas, stress and horizon scaling (Pillar 9 step 9.3)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quant_research.errors import (
    AccountWipedOutError,
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
)
from quant_research.pairs import copula as pair_copula
from quant_research.pairs.pca import fit_curve_pca
from quant_research.risk.closed_form import normal_es, normal_var
from quant_research.risk.copula import (
    GaussianCopula,
    StudentTCopula,
    check_correlation,
    fit_gaussian_copula,
    fit_t_copula,
    joint_crash_probability,
    nearest_correlation,
)
from quant_research.risk.horizon import simulate_h_day, sqrt_time_ratio
from quant_research.risk.portfolio import (
    book_returns,
    copula_book_risk,
    equal_risk_weights,
    exceedance_correlation,
    risk_contributions,
    split_correlation,
)
from quant_research.risk.stress import (
    STRESS_WINDOWS,
    StressWindow,
    bond_book_pnl,
    curve_shocks,
    factor_sds,
    linear_reverse_stress,
    plausibility_radius,
    reverse_stress,
    window_result,
)
from quant_research.vol.simulate import GarchSpec

R3 = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])


# ------------------------------------------------------------------ books


def test_book_returns_go_through_simple_returns() -> None:
    r = np.log(np.array([[1.10, 0.95], [0.90, 1.02]]))
    w = np.array([0.6, 0.4])
    expected = np.log1p(np.array([0.6 * 0.10 - 0.4 * 0.05, -0.6 * 0.10 + 0.4 * 0.02]))
    np.testing.assert_allclose(book_returns(r, w), expected, rtol=1e-14)
    with pytest.raises(AccountWipedOutError):
        book_returns(np.log(np.array([[0.4, 0.5]])), np.array([1.0, 1.0]))
    with pytest.raises(MisalignedDataError):
        book_returns(r, np.ones(3))


def test_equal_risk_weights_known_cases() -> None:
    vols = np.array([0.01, 0.02, 0.04])
    diag = np.diag(vols**2)
    inv = (1 / vols) / (1 / vols).sum()
    np.testing.assert_allclose(equal_risk_weights(diag), inv, rtol=1e-9)
    two = np.array([[1e-4, -0.7e-4 * 0.5], [-0.7e-4 * 0.5, 0.25e-4]])
    np.testing.assert_allclose(equal_risk_weights(two), [1 / 3, 2 / 3], rtol=1e-9)
    cov = np.outer(vols, vols) * R3
    w = equal_risk_weights(cov)
    np.testing.assert_allclose(risk_contributions(w, cov), np.full(3, 1 / 3), atol=1e-9)
    assert w.sum() == pytest.approx(1.0)


def test_covariance_must_be_positive_definite() -> None:
    with pytest.raises(InvalidParameterError):
        equal_risk_weights(np.array([[1.0, 2.0], [2.0, 1.0]]))


# ------------------------------------------------------------------ copulas


def _u(n: int, d: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.001, 0.999, (n, d))


def test_t_copula_density_is_joint_minus_margins() -> None:
    u = _u(200, 3, 1)
    c = StudentTCopula(R3, 4.5)
    x = stats.t.ppf(u, 4.5)
    ref = stats.multivariate_t(shape=R3, df=4.5).logpdf(x) - stats.t.logpdf(x, 4.5).sum(axis=1)
    np.testing.assert_allclose(c.logpdf(u), ref, rtol=1e-10)


def test_gaussian_copula_density_is_joint_minus_margins() -> None:
    u = _u(200, 3, 2)
    x = stats.norm.ppf(u)
    ref = stats.multivariate_normal(cov=R3).logpdf(x) - stats.norm.logpdf(x).sum(axis=1)
    np.testing.assert_allclose(GaussianCopula(R3).logpdf(u), ref, rtol=1e-10)


def test_two_dimensional_case_matches_the_pairs_copula() -> None:
    u = _u(300, 2, 3)
    r = np.array([[1.0, 0.6], [0.6, 1.0]])
    t_pair = pair_copula.Copula("student_t", 0.6, 5.0).logpdf(u[:, 0], u[:, 1])
    g_pair = pair_copula.Copula("gaussian", 0.6).logpdf(u[:, 0], u[:, 1])
    np.testing.assert_allclose(StudentTCopula(r, 5.0).logpdf(u), t_pair, rtol=1e-9)
    np.testing.assert_allclose(GaussianCopula(r).logpdf(u), g_pair, rtol=1e-9)


def test_samples_have_the_right_kendall_tau() -> None:
    u = StudentTCopula(R3, 5.0).sample(20_000, np.random.default_rng(4))
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        tau = stats.kendalltau(u[:, i], u[:, j]).statistic
        assert tau == pytest.approx(2 / math.pi * math.asin(R3[i, j]), abs=0.02)


def test_fits_recover_correlation_and_nu() -> None:
    rng = np.random.default_rng(5)
    u = StudentTCopula(R3, 5.0).sample(6000, rng)
    data = stats.t.ppf(u, 3.0) * 0.01  # margins do not matter to a copula fit
    t_fit = fit_t_copula(data)
    np.testing.assert_allclose(t_fit.corr, R3, atol=0.04)
    assert t_fit.nu == pytest.approx(5.0, abs=1.5)
    g = GaussianCopula(R3).sample(6000, rng)
    np.testing.assert_allclose(fit_gaussian_copula(g).corr, R3, atol=0.04)


def test_t_copula_has_more_joint_crashes_than_gaussian() -> None:
    rng = np.random.default_rng(6)
    n = 400_000
    g = GaussianCopula(R3).sample(n, rng)
    t = StudentTCopula(R3, 4.0).sample(n, rng)
    q = 0.01
    assert np.mean(np.all(t < q, axis=1)) > 2 * np.mean(np.all(g < q, axis=1))
    lam = StudentTCopula(np.array([[1.0, 0.5], [0.5, 1.0]]), 4.0).tail_dependence()[0, 1]
    ref = 2 * stats.t.cdf(-math.sqrt(5 * 0.5 / 1.5), 5)
    assert lam == pytest.approx(ref, rel=1e-12)


def test_joint_crash_probability_matches_simulation() -> None:
    rng = np.random.default_rng(13)
    for cop in (GaussianCopula(R3), StudentTCopula(R3, 4.0)):
        exact = joint_crash_probability(cop, 0.05, rng)
        mc = np.mean(np.all(cop.sample(1_000_000, rng) < 0.05, axis=1))
        assert mc == pytest.approx(exact, rel=0.05)
    indep = GaussianCopula(np.eye(3))
    assert joint_crash_probability(indep, 0.05, rng) == pytest.approx(0.05**3, rel=1e-3)


def test_correlation_checks_and_repair(caplog) -> None:
    bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    with pytest.raises(InvalidParameterError):
        check_correlation(bad)
    fixed, changed = nearest_correlation(bad)
    assert changed and np.allclose(np.diag(fixed), 1.0)
    check_correlation(fixed)
    with pytest.raises(InvalidParameterError):
        check_correlation(np.array([[1.0, 0.2], [0.3, 1.0]]))
    with pytest.raises(InvalidParameterError):
        GaussianCopula(R3).logpdf(np.array([[0.5, 1.0, 0.2]]))


def test_mc_book_var_converges_to_analytic_normal() -> None:
    """Gaussian copula + normal margins = a multivariate normal; for small daily moves the
    book return is close to w'r, whose VaR and ES have closed forms."""
    vols = np.array([0.004, 0.006, 0.005])
    w = np.array([0.5, 0.3, 0.2])
    margins = [lambda u, s=s: stats.norm.ppf(u) * s for s in vols]
    res = copula_book_risk(GaussianCopula(R3), margins, w, 1_000_000, np.random.default_rng(7))
    sd = math.sqrt(w @ (np.outer(vols, vols) * R3) @ w)
    assert res.var99 == pytest.approx(normal_var(0.99) * sd, rel=0.01)
    assert res.es975 == pytest.approx(normal_es(0.975) * sd, rel=0.01)


def test_stressed_and_exceedance_correlation() -> None:
    rng = np.random.default_rng(8)
    r = np.array([[1.0, 0.5], [0.5, 1.0]])
    g = stats.norm.ppf(GaussianCopula(r).sample(200_000, rng))
    t = stats.norm.ppf(StudentTCopula(r, 3.0).sample(200_000, rng))
    eg = exceedance_correlation(g[:, 0], g[:, 1], 0.05)
    et = exceedance_correlation(t[:, 0], t[:, 1], 0.05)
    assert eg < 0.5  # the normal's tail correlation is below its full correlation
    assert et > eg  # tail dependence keeps it higher
    calm, stressed = split_correlation(g, np.abs(g[:, 0]) > 2.0)
    assert calm.shape == stressed.shape == (2, 2)
    with pytest.raises(InvalidParameterError):
        exceedance_correlation(g[:, 0], g[:, 1], 0.5)


# ------------------------------------------------------------------ stress


def test_stress_windows_and_window_result() -> None:
    assert [w.name for w in STRESS_WINDOWS][0] == "1994 bond rout"
    days = pd.bdate_range("2020-01-01", "2020-06-30")
    r = pd.Series(0.0, index=days)
    r.loc["2020-03-02":"2020-03-06"] = -0.01
    r.loc["2020-03-09"] = 0.02
    res = window_result(r, StressWindow("test", date(2020, 3, 1), date(2020, 3, 31)))
    assert res.total_loss == pytest.approx(-math.expm1(-0.03), rel=1e-12)
    assert res.worst_day == pytest.approx(-math.expm1(-0.01))
    assert res.max_drawdown == pytest.approx(-math.expm1(-0.05))
    with pytest.raises(EmptySeriesError):
        window_result(r, StressWindow("x", date(2021, 1, 1), date(2021, 2, 1)))
    with pytest.raises(InvalidParameterError):
        StressWindow("x", date(2021, 2, 1), date(2021, 1, 1))


def test_curve_shocks_from_pca() -> None:
    rng = np.random.default_rng(9)
    tenors = np.array([1, 2, 3, 5, 7, 10, 30.0])
    load = np.column_stack([np.ones(7), (tenors - 8) / 10, ((tenors - 8) / 10) ** 2 - 0.4])
    f = rng.standard_normal((3000, 3)) * np.array([6e-4, 2e-4, 1e-4])
    dy = f @ load.T + 1e-5 * rng.standard_normal((3000, 7))
    y = 0.03 + np.cumsum(dy, axis=0)
    fit = fit_curve_pca(y, 3)
    sds = factor_sds(np.diff(y, axis=0), fit)
    shocks = curve_shocks(fit, sds, size=3.0, horizon=4)
    assert shocks.shape == (3, 7)
    np.testing.assert_allclose(np.linalg.norm(shocks, axis=1), 3.0 * sds * 2.0, rtol=1e-12)
    level = shocks[0]
    assert np.all(level > 0)  # first factor reads as a parallel move
    pnl = bond_book_pnl(level, np.full(7, 1 / 7), tenors * 0.9)
    assert pnl[0] < 0


def test_bond_pnl_convexity() -> None:
    dy = np.array([[0.01, 0.01], [-0.01, -0.01]])
    pnl = bond_book_pnl(dy, np.array([0.5, 0.5]), np.array([5.0, 10.0]), np.array([30.0, 120.0]))
    lin = -0.5 * (5 + 10) * 0.01
    conv = 0.5 * 0.5 * (30 + 120) * 1e-4
    np.testing.assert_allclose(pnl, [lin + conv, -lin + conv], rtol=1e-12)


def test_reverse_stress_matches_closed_form_for_a_linear_book() -> None:
    vols = np.array([0.01, 0.02, 0.015])
    cov = np.outer(vols, vols) * R3
    w = np.array([0.4, -0.2, 0.8])
    k = plausibility_radius(3, 0.99)
    exact = linear_reverse_stress(cov, w, k)
    found = reverse_stress(cov, lambda x: -float(w @ x), k, np.full(3, -0.001))
    assert found.loss == pytest.approx(exact.loss, rel=1e-6)
    np.testing.assert_allclose(found.scenario, exact.scenario, rtol=1e-4, atol=1e-8)
    assert found.distance == pytest.approx(k, rel=1e-6)
    assert k == pytest.approx(math.sqrt(stats.chi2.ppf(0.99, 3)))


def test_reverse_stress_on_a_convex_book_beats_the_linear_point() -> None:
    cov = np.diag([1e-4, 4e-4])
    d, c = np.array([5.0, 10.0]), np.array([30.0, 120.0])
    w = np.array([0.5, 0.5])

    def loss(x: np.ndarray) -> float:
        return -float(bond_book_pnl(x, w, d, c)[0])

    k = plausibility_radius(2, 0.99)
    lin = linear_reverse_stress(cov, -w * d, k)  # duration-only approximation
    found = reverse_stress(cov, loss, k, lin.scenario)
    assert found.loss >= loss(lin.scenario) - 1e-12


# ------------------------------------------------------------------ horizon


def test_sqrt_time_is_exact_for_iid_normal() -> None:
    iid = GarchSpec(kind="garch", omega=1e-4, alpha=0.0, beta=0.0, nu=None)
    v, e = sqrt_time_ratio(iid, 1e-4, 10, 0.99, 400_000, np.random.default_rng(10))
    assert v == pytest.approx(1.0, abs=0.015) and e == pytest.approx(1.0, abs=0.015)


def test_h_day_variance_follows_the_garch_closed_form() -> None:
    """E[sum of h variances] = h v + (s2 - v)(1 - p^h)/(1 - p): mean reversion."""
    spec = GarchSpec(kind="garch", omega=2e-6, alpha=0.08, beta=0.90, nu=6.0)
    v, p = spec.unconditional_variance, spec.persistence
    for m in (0.25, 4.0):
        sims = simulate_h_day(spec, m * v, 10, 400_000, np.random.default_rng(12))
        closed = 10 * v + (m * v - v) * (1 - p**10) / (1 - p)
        assert sims.var() == pytest.approx(closed, rel=0.01)


def test_sqrt_time_ratio_falls_as_the_starting_volatility_rises() -> None:
    """From a calm start the rule understates 10-day risk; from a stressed start it does less
    so (or overstates). With normal shocks the vol-of-vol mixture still fattens the 10-day
    tail, so the ratio stays above one; that is a result, not a known answer."""
    for nu in (None, 6.0):
        spec = GarchSpec(kind="garch", omega=2e-6, alpha=0.08, beta=0.90, nu=nu)
        v = spec.unconditional_variance
        rng = np.random.default_rng(11)
        ratios = [sqrt_time_ratio(spec, m * v, 10, 0.99, 200_000, rng)[0] for m in (0.25, 1, 4)]
        assert ratios[0] > ratios[1] > ratios[2]
        assert ratios[0] > 1.03


def test_simulate_h_day_rejects_bad_input() -> None:
    spec = GarchSpec()
    with pytest.raises(InvalidParameterError):
        simulate_h_day(spec, -1.0, 10, 5000, np.random.default_rng(0))
    with pytest.raises(InvalidParameterError):
        simulate_h_day(GarchSpec(kind="egarch", omega=-0.1, beta=0.98), 1e-4, 10, 5000,
                       np.random.default_rng(0))  # fmt: skip
