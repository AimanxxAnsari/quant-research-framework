"""Pillar 10 stylised markets, true values of portfolios and the max Sharpe reference."""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError
from quant_research.portfolio import simulate as sm
from quant_research.portfolio import weights as wt
from quant_research.portfolio.errors import OptimisationError


def test_market_parameters_are_what_the_spec_says() -> None:
    m = sm.stylised_market()
    spec = sm.MarketSpec()
    vol_a = np.sqrt(np.diag(m.cov) * 12)
    np.testing.assert_allclose(vol_a[:7], spec.bond_vols)
    np.testing.assert_allclose(vol_a[7:], spec.fx_vol)
    sharpe_a = m.mean * 12 / vol_a
    np.testing.assert_allclose(sharpe_a, [*spec.bond_sharpes, *spec.fx_sharpes])
    corr = m.cov / np.outer(vol_a, vol_a) * 12
    assert corr[0, 2] == pytest.approx(0.81) and corr[7, 8] == pytest.approx(0.5)
    assert corr[0, 10] == 0.0
    with pytest.raises(InvalidParameterError):
        sm.MarketSpec(bond_vols=(0.01,))


def test_single_asset_sharpe_and_ce_are_exact() -> None:
    m = sm.one_factor_market()
    w = np.zeros(16)
    w[3] = 1.0
    vol = np.sqrt(m.cov[3, 3])
    assert sm.true_sharpe(w, m) == pytest.approx(m.mean[3] / vol * np.sqrt(12))
    assert sm.certainty_equivalent(w, m, 2.0) == pytest.approx(12 * (m.mean[3] - m.cov[3, 3]))


def test_simulated_returns_converge_to_the_truth() -> None:
    m = sm.stylised_market()
    x = sm.simulate_returns(m, 400_000, np.random.default_rng(1))
    np.testing.assert_allclose(np.cov(x, rowvar=False), m.cov, atol=3e-6)
    np.testing.assert_allclose(x.mean(axis=0), m.mean, atol=2e-4)


def test_max_sharpe_closed_form_and_long_only_optimality() -> None:
    m = sm.stylised_market()
    tan = wt.max_sharpe(m.mean, m.cov, long_only=False)
    expected = np.sqrt(m.mean @ np.linalg.solve(m.cov, m.mean) * 12)
    assert sm.true_sharpe(tan, m) == pytest.approx(expected, rel=1e-10)
    lo = wt.max_sharpe(m.mean, m.cov)
    assert lo.min() >= 0 and lo.sum() == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    best = max(sm.true_sharpe(w, m) for w in rng.dirichlet(np.full(16, 0.3), 5000))
    assert sm.true_sharpe(lo, m) >= best
    with pytest.raises(OptimisationError):
        wt.max_sharpe(-np.abs(m.mean), m.cov)


def test_turnover() -> None:
    assert sm.turnover([1.0, 0.0], [0.0, 1.0]) == 1.0
    assert sm.turnover([0.5, 0.5], [0.5, 0.5]) == 0.0
