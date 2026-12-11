"""PCA stat arb: exact properties, no look-ahead, and known answers on simulated data."""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.pairs.pca import (
    butterfly_weights,
    curve_residuals,
    factor_residuals,
    fit_curve_pca,
    pca,
    pca_s_scores,
)
from quant_research.pairs.simulate import (
    CurveSpec,
    PanelSpec,
    nelson_siegel_loadings,
    simulate_curve,
    simulate_panel,
)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- generic PCA


def test_pca_vectors_are_orthonormal_and_ordered() -> None:
    x = rng(1).normal(size=(500, 6)) @ rng(2).normal(size=(6, 6))
    f = pca(x, 3, correlation=False)
    assert np.allclose(f.vectors.T @ f.vectors, np.eye(3), atol=1e-12)
    assert np.all(np.diff(f.eigenvalues) <= 0)
    assert np.all(f.vectors.sum(axis=0) > 0)
    assert 0 < f.explained.sum() < 1


# ---------------------------------------------------------------- stocks


def test_residuals_are_orthogonal_to_the_factors_and_sum_to_zero() -> None:
    p = simulate_panel(PanelSpec(n_days=300, n_stocks=20, n_sectors=2), rng(3))
    res = factor_residuals(p.returns, k=3)
    assert np.allclose(res.factor_returns.T @ res.residuals, 0.0, atol=1e-12)
    assert np.allclose(res.residuals.sum(axis=0), 0.0, atol=1e-12)


def test_s_scores_follow_the_true_residual_deviation() -> None:
    # for mean-reverting stocks the s-score should track the true standardised residual level
    spec = PanelSpec(n_days=900, n_stocks=40, n_sectors=4, half_life_range=(3.0, 10.0),
                     share_random_walk=0.25)  # fmt: skip
    p = simulate_panel(spec, rng(4))
    s = pca_s_scores(p.returns, k=5, pca_window=252, ou_window=60, max_half_life=30.0)
    corrs = []
    for i in np.flatnonzero(np.isfinite(p.half_life)):
        x = p.residual[1:, i]
        ok = np.isfinite(s[:, i])
        corrs.append(np.corrcoef(s[ok, i], x[ok])[0, 1])
    assert np.median(corrs) > 0.6


def test_half_life_filter_scores_random_walks_less_often() -> None:
    # the filter separates the groups, but weakly: a 60-day AR(1) makes random walks look
    # mean-reverting. The bias correction widens the gap at the cost of scoring fewer days of
    # the true mean-reverters (the study measures both)
    spec = PanelSpec(n_days=800, n_stocks=40, n_sectors=4, half_life_range=(3.0, 10.0),
                     share_random_walk=0.5)  # fmt: skip
    p = simulate_panel(spec, rng(5))
    rw = np.isinf(p.half_life)
    gap = {}
    for bc in (False, True):
        s = pca_s_scores(p.returns, k=5, max_half_life=15.0, bias_correct=bc)[252:]
        scored = np.isfinite(s).mean(axis=0)
        assert scored[~rw].mean() > 0.6
        gap[bc] = scored[~rw].mean() - scored[rw].mean()
    assert gap[False] > 0.15
    assert gap[True] > gap[False]


def test_s_scores_have_no_look_ahead() -> None:
    p = simulate_panel(PanelSpec(n_days=420, n_stocks=12, n_sectors=2), rng(6))
    full = pca_s_scores(p.returns, k=3, pca_window=252)
    cut = pca_s_scores(p.returns[:330], k=3, pca_window=252)
    assert np.allclose(full[:330], cut, equal_nan=True)
    assert np.isnan(full[:251]).all()


# ---------------------------------------------------------------- curve


def test_three_curve_factors_explain_almost_everything_and_span_nelson_siegel() -> None:
    c = simulate_curve(CurveSpec(), rng(7))
    fit = fit_curve_pca(c.yields, k=3)
    assert fit.explained.sum() > 0.95
    q, _ = np.linalg.qr(nelson_siegel_loadings(CurveSpec().tenors, CurveSpec().lam))
    assert np.linalg.svd(q.T @ fit.loadings, compute_uv=False).min() > 0.95


def test_curve_residual_is_orthogonal_and_tracks_the_true_noise() -> None:
    c = simulate_curve(CurveSpec(), rng(8))
    fit = fit_curve_pca(c.yields, k=3)
    r = curve_residuals(c.yields, fit)
    assert np.allclose(r @ fit.loadings, 0.0, atol=1e-10)
    # the residual is the true noise with its factor-shaped part projected out
    m = np.eye(len(CurveSpec().tenors)) - fit.loadings @ fit.loadings.T
    target = (c.noise - c.noise.mean(axis=0)) @ m
    corr = [np.corrcoef(r[:, j], target[:, j])[0, 1] for j in range(r.shape[1])]
    assert min(corr) > 0.9


def test_butterfly_has_no_level_or_slope_exposure() -> None:
    c = simulate_curve(CurveSpec(), rng(9))
    w = fit_curve_pca(c.yields).loadings
    b = butterfly_weights(w, wings=(0, 4), belly=2)
    assert b[2] == 1.0 and np.count_nonzero(b) == 3
    assert np.allclose(b @ w[:, :2], 0.0, atol=1e-10)
    assert b[0] < 0 and b[4] < 0  # long belly, short both wings


def test_curve_inputs_are_checked() -> None:
    c = simulate_curve(CurveSpec(n_days=200), rng(0))
    fit = fit_curve_pca(c.yields)
    with pytest.raises(MisalignedDataError):
        curve_residuals(c.yields[:, :5], fit)
    with pytest.raises(InvalidParameterError):
        butterfly_weights(fit.loadings, wings=(0, 2), belly=2)
    with pytest.raises(InvalidParameterError):
        fit_curve_pca(c.yields, k=7)
    with pytest.raises(InvalidParameterError):
        CurveSpec(tenors=(2.0, 1.0, 5.0, 10.0), noise_half_life=(5.0,) * 4)
    with pytest.raises(InvalidParameterError):
        pca_s_scores(rng(1).normal(size=(100, 3)), k=1, pca_window=60, ou_window=80)
