"""Pillar 6 simulated markets: identities hold exactly and the truth is recoverable."""

from __future__ import annotations

import math

import numpy as np
import pytest
from statsmodels.tsa.stattools import adfuller

from quant_research.errors import InvalidParameterError, ResearchInputError
from quant_research.pairs.simulate import (
    PairSpec,
    PanelSpec,
    phi_from_half_life,
    simulate_pair,
    simulate_panel,
)
from quant_research.stats.mean_reversion import ar1_fit, engle_granger


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _adf_rejects(x: np.ndarray) -> bool:
    """ADF with one lag rejects a unit root at 5%."""
    return bool(adfuller(x, maxlag=1, autolag=None, result_object=False)[1] < 0.05)


# ---------------------------------------------------------------- pair


def test_pair_identity_holds_exactly() -> None:
    p = simulate_pair(PairSpec(alpha=0.3, beta_sigma=0.002, break_at=1000), rng())
    assert np.allclose(p.y - 0.3 - p.beta * p.x, p.spread, atol=1e-13)


def test_constant_pair_is_found_cointegrated_with_the_true_hedge_ratio() -> None:
    p = simulate_pair(PairSpec(n=5000, beta=1.5), rng(1))
    eg = engle_granger(p.y, p.x)
    assert eg["p_value"] < 0.01
    assert abs(eg["beta"] - 1.5) < 0.02
    assert np.all(p.cointegrated) and np.all(p.beta == 1.5)


def test_spread_half_life_is_recovered() -> None:
    p = simulate_pair(PairSpec(n=20000, half_life=10.0), rng(2))
    assert abs(ar1_fit(p.spread)["half_life"] - 10.0) < 1.0


def test_break_turns_the_spread_into_a_random_walk() -> None:
    # across seeds, ADF rejects a unit root before the break nearly always and rarely after
    pre, post = [], []
    for seed in range(40):
        p = simulate_pair(PairSpec(n=2000, break_at=1000), rng(seed))
        pre.append(_adf_rejects(p.spread[:1000]))
        post.append(_adf_rejects(p.spread[1000:]))
        assert p.cointegrated[:1000].all() and not p.cointegrated[1000:].any()
    assert np.mean(pre) > 0.95
    assert np.mean(post) < 0.2


def test_drifting_hedge_ratio_has_the_stated_step_size() -> None:
    p = simulate_pair(PairSpec(n=20000, beta_sigma=0.003), rng(3))
    assert np.std(np.diff(p.beta)) == pytest.approx(0.003, rel=0.03)
    assert p.beta[0] == 1.0


def test_pair_is_reproducible_from_its_seed() -> None:
    a, b = simulate_pair(PairSpec(), rng(7)), simulate_pair(PairSpec(), rng(7))
    c = simulate_pair(PairSpec(), rng(8))
    assert np.array_equal(a.y, b.y) and not np.array_equal(a.y, c.y)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 2},
        {"half_life": 0.0},
        {"half_life": -5.0},
        {"spread_sigma": 0.0},
        {"x_sigma": float("nan")},
        {"beta_sigma": -0.1},
        {"break_at": 0},
        {"break_at": 2520},
    ],
)
def test_pair_spec_rejects_bad_inputs(kwargs: dict[str, float]) -> None:
    with pytest.raises(InvalidParameterError):
        PairSpec(**kwargs)  # type: ignore[arg-type]


def test_phi_from_half_life() -> None:
    assert phi_from_half_life(1.0) == 0.5
    assert phi_from_half_life(math.inf) == 1.0
    assert phi_from_half_life(10.0) ** 10 == pytest.approx(0.5)
    with pytest.raises(ResearchInputError):
        phi_from_half_life(0.0)


# ---------------------------------------------------------------- panel


def test_panel_identity_holds_exactly() -> None:
    p = simulate_panel(PanelSpec(n_days=500), rng())
    factor_part = np.vstack([np.zeros((1, p.loadings.shape[0])),
                             np.cumsum(p.factor_returns @ p.loadings.T, axis=0)])  # fmt: skip
    assert np.allclose(p.log_prices - math.log(100.0) - factor_part,
                       p.residual - p.residual[0], atol=1e-12)  # fmt: skip
    assert np.allclose(np.diff(p.log_prices, axis=0), p.returns, atol=1e-14)


def test_panel_shapes_sectors_and_random_walk_share() -> None:
    s = PanelSpec(n_days=300, n_stocks=21, n_sectors=4, share_random_walk=0.25)
    p = simulate_panel(s, rng())
    assert p.log_prices.shape == (301, 21) and p.returns.shape == (300, 21)
    assert p.factor_returns.shape == (300, 5) and p.loadings.shape == (21, 5)
    assert np.bincount(p.sector).tolist() == [6, 5, 5, 5]
    assert int(np.isinf(p.half_life).sum()) == 5  # floor(0.25 * 21)
    # each stock loads on the market and on its own sector only
    assert np.all(p.loadings[:, 0] > 0)
    assert np.all((p.loadings[:, 1:] > 0).sum(axis=1) == 1)
    assert np.all(p.loadings[np.arange(21), 1 + p.sector] > 0)


def test_pca_recovers_the_factor_subspace() -> None:
    # the top 1 + n_sectors principal components should span the true loadings: the smallest
    # canonical correlation between the two subspaces is close to one
    s = PanelSpec(n_days=2520, n_stocks=60, n_sectors=4)
    p = simulate_panel(s, rng(4))
    k = 1 + s.n_sectors
    r = p.returns - p.returns.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(r, rowvar=False))
    pcs = vecs[:, -k:]
    q_true, _ = np.linalg.qr(p.loadings)
    cos = np.linalg.svd(q_true.T @ pcs, compute_uv=False)
    assert cos.min() > 0.9


def test_residual_half_lives_are_recovered() -> None:
    s = PanelSpec(n_days=5000, n_stocks=40, n_sectors=4, half_life_range=(5.0, 20.0))
    p = simulate_panel(s, rng(5))
    fits = np.array([ar1_fit(p.residual[:, i])["half_life"] for i in range(40)])
    mr = np.isfinite(p.half_life)
    rel = np.abs(fits[mr] / p.half_life[mr] - 1.0)
    assert np.median(rel) < 0.1
    # random-walk residuals look far slower than any true half-life
    assert np.all(fits[~mr] > 100)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_days": 2},
        {"n_sectors": 0},
        {"n_stocks": 7, "n_sectors": 4},
        {"market_sigma": 0.0},
        {"resid_sigma": -0.01},
        {"loading_range": (0.0, 1.0)},
        {"loading_range": (1.3, 0.7)},
        {"half_life_range": (5.0, math.inf)},
        {"share_random_walk": 1.0},
    ],
)
def test_panel_spec_rejects_bad_inputs(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidParameterError):
        PanelSpec(**kwargs)  # type: ignore[arg-type]
