"""Pillar 10 allocators: closed forms, KKT, equal risk contributions and HRP known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.cluster.hierarchy as sch

from quant_research.errors import InvalidParameterError
from quant_research.portfolio import allocators as al
from quant_research.portfolio import weights as wt
from quant_research.portfolio.hrp import hrp_weights, quasi_diagonal_order
from quant_research.portfolio.risk import portfolio_vol, risk_contributions, risk_shares


def _cov(vols: list[float], rho: float | np.ndarray) -> np.ndarray:
    s = np.asarray(vols)
    n = len(s)
    c = np.full((n, n), rho) if np.isscalar(rho) else np.asarray(rho)
    np.fill_diagonal(c, 1.0)
    return np.outer(s, s) * c


def _random_cov(p: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2 * p, p))
    return a.T @ a / (2 * p) * 1e-3


def test_two_asset_min_variance_closed_form() -> None:
    s1, s2, rho = 0.10, 0.20, 0.3
    cov = _cov([s1, s2], rho)
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    np.testing.assert_allclose(wt.min_variance(cov, long_only=False), [w1, 1 - w1], atol=1e-14)
    np.testing.assert_allclose(wt.min_variance(cov, long_only=True), [w1, 1 - w1], atol=1e-12)


def test_min_variance_general_closed_form_and_long_only_corner() -> None:
    cov = _random_cov(6, 1)
    inv1 = np.linalg.solve(cov, np.ones(6))
    np.testing.assert_allclose(wt.min_variance(cov, long_only=False), inv1 / inv1.sum(),
                               rtol=1e-10)  # fmt: skip
    # highly correlated pair with different vols: unconstrained shorts the riskier one
    cov2 = _cov([0.1, 0.2], 0.9)
    assert wt.min_variance(cov2, long_only=False)[1] < 0
    np.testing.assert_allclose(wt.min_variance(cov2, long_only=True), [1.0, 0.0], atol=1e-12)


def test_long_only_min_variance_beats_every_random_long_only_portfolio() -> None:
    cov = _random_cov(8, 2)
    w = wt.min_variance(cov)
    assert w.min() >= 0 and w.sum() == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    others = rng.dirichlet(np.ones(8), size=2000)
    assert (np.einsum("ij,jk,ik->i", others, cov, others) >= w @ cov @ w - 1e-15).all()


def test_mean_variance_closed_form_and_limits() -> None:
    cov = _random_cov(5, 3)
    mu = np.array([0.01, 0.005, 0.002, 0.008, 0.004])
    g = 4.0
    w = wt.mean_variance(mu, cov, g, long_only=False)
    inv = np.linalg.inv(cov)
    one = np.ones(5)
    lam = (1 - one @ inv @ mu / g) / (one @ inv @ one)
    np.testing.assert_allclose(w, inv @ (mu / g + lam * one), rtol=1e-10)
    # very high risk aversion -> minimum variance
    np.testing.assert_allclose(wt.mean_variance(mu, cov, 1e9, long_only=True),
                               wt.min_variance(cov), atol=1e-7)  # fmt: skip
    # equal means: the mean term cannot move weights off minimum variance
    np.testing.assert_allclose(wt.mean_variance(np.full(5, 0.01), cov, g, long_only=False),
                               wt.min_variance(cov, long_only=False), atol=1e-12)  # fmt: skip
    with pytest.raises(InvalidParameterError):
        wt.mean_variance(mu, cov, 0.0)


def test_risk_contributions_add_up_to_portfolio_vol() -> None:
    cov = _random_cov(7, 4)
    w = np.random.default_rng(1).normal(size=7)
    assert risk_contributions(w, cov).sum() == pytest.approx(portfolio_vol(w, cov), rel=1e-12)
    assert risk_shares(w, cov).sum() == pytest.approx(1.0)


def test_erc_on_equal_correlations_is_inverse_vol() -> None:
    cov = _cov([0.05, 0.10, 0.20, 0.08], 0.4)
    np.testing.assert_allclose(wt.equal_risk_contribution(cov), wt.inverse_vol(cov), atol=1e-10)
    np.testing.assert_allclose(wt.equal_risk_contribution(np.diag([0.01, 0.04])),
                               [2 / 3, 1 / 3], atol=1e-12)  # fmt: skip


@pytest.mark.parametrize("seed", range(5))
def test_erc_contributions_are_equal_and_budgets_are_met(seed: int) -> None:
    cov = _random_cov(10, seed)
    w = wt.equal_risk_contribution(cov)
    np.testing.assert_allclose(risk_shares(w, cov), 0.1, atol=1e-9)
    b = np.arange(1.0, 11.0)
    wb = wt.equal_risk_contribution(cov, budget=b)
    np.testing.assert_allclose(risk_shares(wb, cov), b / b.sum(), atol=1e-9)


def test_hrp_on_a_diagonal_covariance_is_inverse_variance() -> None:
    cov = np.diag([0.01, 0.04, 0.02, 0.09, 0.005])
    np.testing.assert_allclose(hrp_weights(cov), wt.inverse_variance(cov), atol=1e-14)


def test_hrp_on_two_blocks_keeps_blocks_together() -> None:
    block = np.full((3, 3), 0.8)
    corr = np.zeros((6, 6))
    corr[:3, :3] = corr[3:, 3:] = block
    vols = [0.1, 0.2, 0.15, 0.05, 0.07, 0.06]
    cov = _cov(vols, corr)
    order = list(quasi_diagonal_order(cov))
    # assets 0, 1, 2 sit together and so do 3, 4, 5: the bisection cuts between the blocks
    assert set(order[:3]) in ({0, 1, 2}, {3, 4, 5})
    w = hrp_weights(cov)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()


def _paper_hrp(cov: np.ndarray) -> np.ndarray:
    """Lopez de Prado (2016), appendix code, transcribed with pandas as the reference."""
    cov_df = pd.DataFrame(cov)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    dist = np.sqrt(np.clip((1 - corr) / 2.0, 0.0, None))
    link = sch.linkage(dist, "single")  # rows as observations, as in the paper
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    n = link[-1, 3]
    while sort_ix.max() >= n:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= n]
        i, j = df0.index, df0.values - n
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    items = sort_ix.tolist()
    w = pd.Series(1.0, index=items)
    c_items = [items]
    while c_items:
        c_items = [c[j:k] for c in c_items for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))
                   if len(c) > 1]  # fmt: skip
        for i in range(0, len(c_items), 2):
            out = []
            for items_ in (c_items[i], c_items[i + 1]):
                sub = cov_df.loc[items_, items_].to_numpy()
                ivp = 1.0 / np.diag(sub)
                ivp /= ivp.sum()
                out.append(ivp @ sub @ ivp)
            alpha = 1 - out[0] / (out[0] + out[1])
            w[c_items[i]] *= alpha
            w[c_items[i + 1]] *= 1 - alpha
    return w.sort_index().to_numpy()


@pytest.mark.filterwarnings("ignore::scipy.cluster.hierarchy.ClusterWarning")
@pytest.mark.parametrize("seed", range(6))
def test_hrp_matches_the_papers_code(seed: int) -> None:
    cov = _random_cov(9, 100 + seed)
    np.testing.assert_allclose(hrp_weights(cov), _paper_hrp(cov), atol=1e-14)


def test_hrp_copes_with_a_singular_covariance() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(5, 8)) * 0.01
    cov = np.cov(x, rowvar=False)
    w = hrp_weights(cov)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()


def test_standard_methods_all_return_fully_invested_weights() -> None:
    rng = np.random.default_rng(9)
    x = rng.multivariate_normal(np.full(16, 0.004), _random_cov(16, 9) * 0.3, size=120)
    methods = al.standard_methods()
    assert [m.name for m in methods][0] == "1/N" and len(methods) == 8
    for m in methods:
        w = m.weights(x)
        assert w.shape == (16,) and w.sum() == pytest.approx(1.0, abs=1e-10), m.name
        assert w.min() >= -1e-12, m.name
    with pytest.raises(InvalidParameterError):
        al.estimate_cov(x, "nope")  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", range(4))
def test_active_set_repairs_any_starting_support(seed: int) -> None:
    # min variance on a correlated universe holds only some assets; starting from all of them,
    # or from one, must reach the same answer as the solver
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(8, 1))
    cov = f @ f.T * 1e-3 + np.diag(rng.uniform(1e-5, 4e-4, 8))
    target = wt.min_variance(cov)
    c = np.zeros(8)
    for start in (np.ones(8, bool), np.eye(8, dtype=bool)[0]):
        np.testing.assert_allclose(wt._active_set(cov, c, start), target, atol=1e-12)
