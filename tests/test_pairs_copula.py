"""Copulas: formulas checked against each other, parameters recovered, the rule by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from quant_research.errors import InvalidParameterError
from quant_research.pairs.copula import (
    Copula,
    CopulaRule,
    ecdf_transform,
    fit_copulas,
    pseudo_obs,
    sample,
)

CASES = [
    Copula("gaussian", 0.6),
    Copula("gaussian", -0.4),
    Copula("student_t", 0.5, nu=4.0),
    Copula("clayton", 2.0),
    Copula("gumbel", 1.8),
    Copula("frank", 5.0),
    Copula("frank", -3.0),
]
GRID = np.linspace(0.05, 0.95, 7)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.mark.parametrize("c", CASES, ids=lambda c: f"{c.family}-{c.theta}")
def test_h_differentiates_to_the_density(c: Copula) -> None:
    # d/du P(U <= u | V = v) is the copula density: ties the two sets of formulas together
    u, v = np.meshgrid(GRID, GRID)
    d = 1e-5
    num = (c.h(u + d, v) - c.h(u - d, v)) / (2 * d)
    assert np.allclose(num, np.exp(c.logpdf(u, v)), rtol=1e-4)


@pytest.mark.parametrize("c", CASES, ids=lambda c: f"{c.family}-{c.theta}")
def test_h_is_a_distribution_function_in_u(c: Copula) -> None:
    u = np.linspace(1e-6, 1 - 1e-6, 400)
    for v in (0.1, 0.5, 0.9):
        h = c.h(u, np.full_like(u, v))
        assert np.all(np.diff(h) >= -1e-12)
        assert h[0] < 0.01 and h[-1] > 0.99


@pytest.mark.parametrize("c", CASES, ids=lambda c: f"{c.family}-{c.theta}")
def test_samples_have_the_implied_kendall_tau(c: Copula) -> None:
    u, v = sample(c, 4000, rng(1))
    assert stats.kendalltau(u, v).statistic == pytest.approx(c.tau(), abs=0.03)


def test_gaussian_sampler_agrees_with_a_direct_normal_draw() -> None:
    # an independent route: correlated normals through the normal CDF
    z = rng(2).multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 4000)
    direct = stats.kendalltau(z[:, 0], z[:, 1]).statistic
    u, v = sample(Copula("gaussian", 0.6), 4000, rng(3))
    assert stats.kendalltau(u, v).statistic == pytest.approx(direct, abs=0.03)


def test_known_tau_values() -> None:
    assert Copula("clayton", 2.0).tau() == pytest.approx(0.5)
    assert Copula("gumbel", 2.0).tau() == pytest.approx(0.5)
    assert Copula("gaussian", math.sin(math.pi / 4)).tau() == pytest.approx(0.5)
    # Frank's tau is odd in theta and about 0.5 near theta = 5.74 (Nelsen 2006, table 5.1 style)
    assert Copula("frank", -4.0).tau() == pytest.approx(-Copula("frank", 4.0).tau())
    assert Copula("frank", 5.74).tau() == pytest.approx(0.5, abs=0.005)


TAILED = [Copula("clayton", 2.0), Copula("gumbel", 2.0), Copula("student_t", 0.6, nu=3.0)]


@pytest.mark.parametrize("c", TAILED, ids=lambda c: c.family)
def test_fit_recovers_the_family_and_tau_for_tail_dependent_copulas(c: Copula) -> None:
    u, v = sample(c, 3000, rng(4))
    # turn the uniforms into returns-like margins; the fit only sees ranks
    best = fit_copulas(stats.norm.ppf(u) * 0.01, stats.t.ppf(v, 5) * 0.02)[0]
    assert best.family == c.family
    assert best.tau() == pytest.approx(c.tau(), abs=0.04)


def test_negative_dependence_skips_one_sided_families() -> None:
    u, v = sample(Copula("gaussian", -0.5), 1500, rng(5))
    fams = {f.family for f in fit_copulas(u, v)}
    assert fams == {"gaussian", "student_t", "frank"}


def test_marginal_transforms() -> None:
    assert pseudo_obs([3.0, 1.0, 2.0]).tolist() == [0.75, 0.25, 0.5]
    f = np.arange(1.0, 10.0)  # 9 formation values
    out = ecdf_transform(f, [0.0, 1.0, 5.5, 100.0])
    assert out.tolist() == [0.1, 0.1, 0.5, 0.9]


def test_rule_by_hand() -> None:
    h_yx = [0.5, 0.03, 0.2, 0.6, 0.97, 0.7, 0.4, float("nan")]
    h_xy = [0.5, 0.98, 0.5, 0.5, 0.01, 0.5, 0.5, 0.5]
    assert CopulaRule().positions(h_yx, h_xy).tolist() == [0, 1, 1, 0, -1, -1, 0, 0]


def test_inputs_are_checked() -> None:
    with pytest.raises(InvalidParameterError):
        Copula("clayton", -1.0)
    with pytest.raises(InvalidParameterError):
        Copula("gumbel", 0.5)
    with pytest.raises(InvalidParameterError):
        Copula("student_t", 0.5, nu=2.0)
    with pytest.raises(InvalidParameterError):
        Copula("frank", 0.0)
    with pytest.raises(InvalidParameterError):
        Copula("joe", 2.0)
    with pytest.raises(InvalidParameterError):
        Copula("gaussian", 0.5).h([0.0], [0.5])
    with pytest.raises(InvalidParameterError):
        CopulaRule(entry=0.6)
