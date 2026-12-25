"""Maximum likelihood for the Markov-switching model by EM (Baum-Welch).

Each iteration runs the Hamilton filter and Kim smoother (E step) and then updates, with
gamma_t(j) = P(s_t = j | all) and xi_t(i, j) = P(s_t = i, s_{t+1} = j | all):

    mu_j      = sum_t gamma_t(j) r_t / sum_t gamma_t(j)
    sigma_j^2 = sum_t gamma_t(j) (r_t - mu_j)^2 / sum_t gamma_t(j)   (floored, see below)
    P[i, j]   = sum_t xi_t(i, j) / sum_j sum_t xi_t(i, j)
    initial   = gamma_0

The first-day distribution is estimated (the textbook Baum-Welch step), which makes the
likelihood rise at every iteration. statsmodels instead ties it to the stationary
distribution; the two differ by one day's worth of likelihood.

A variance floor (a small fraction of the sample variance) stops a state from collapsing onto
a few identical days, where the likelihood is unbounded. A state left with fewer than
``min_state_days`` expected days is a failed fit and raises RegimeEstimationError.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError
from quant_research.regimes.base import FloatArray, RegimeEstimationError, check_returns
from quant_research.regimes.markov import (
    MarkovSwitchingParams,
    SmoothResult,
    hamilton_filter,
    kim_smoother,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EMConfig:
    """Settings for the EM fit.

    ``tol`` is the change in total log-likelihood, relative to its size, below which the fit
    has converged. ``var_floor`` is the smallest state variance as a fraction of the sample
    variance. ``n_starts`` random starts are tried besides the deterministic one (only when
    no start is given); ``seed`` fixes them. ``stay`` is the starting P[j, j].
    """

    k: int = 2
    max_iter: int = 500
    tol: float = 1e-9
    var_floor: float = 1e-3
    min_state_days: float = 5.0
    n_starts: int = 2
    seed: int = 2026
    stay: float = 0.98

    def __post_init__(self) -> None:
        if self.k < 1:
            raise InvalidParameterError("k must be at least 1")
        if self.max_iter < 1 or self.n_starts < 0:
            raise InvalidParameterError("max_iter must be positive and n_starts non-negative")
        if not (self.tol > 0 and 0 < self.var_floor < 1 and self.min_state_days >= 0):
            raise InvalidParameterError("need tol > 0, 0 < var_floor < 1, min_state_days >= 0")
        if not 0 < self.stay < 1:
            raise InvalidParameterError("stay must be in (0, 1)")


@dataclass(frozen=True)
class MarkovSwitchingFit:
    """A fitted model (states sorted by variance) and how the fit went.

    ``loglik_path`` holds the log-likelihood before each EM update of the winning start;
    the last entry is the likelihood of ``params``.
    """

    params: MarkovSwitchingParams
    loglik: float
    n_obs: int
    n_iter: int
    converged: bool
    loglik_path: FloatArray

    @property
    def n_params(self) -> int:
        """Free parameters: k means, k variances, k(k-1) transition probabilities."""
        k = self.params.k
        return 2 * k + k * (k - 1)

    @property
    def bic(self) -> float:
        """Schwarz criterion, -2 loglik + n_params ln(T); lower is better."""
        return float(-2.0 * self.loglik + self.n_params * np.log(self.n_obs))


def _m_step(x: FloatArray, sm: SmoothResult, floor: float, cfg: EMConfig) -> MarkovSwitchingParams:
    gamma = sm.smoothed
    weight = gamma.sum(axis=0)
    if np.any(weight < cfg.min_state_days):
        raise RegimeEstimationError(
            f"a state has only {weight.min():.1f} expected days (need {cfg.min_state_days})"
        )
    mu = gamma.T @ x / weight
    var = np.einsum("tj,tj->j", gamma, (x[:, None] - mu[None, :]) ** 2) / weight
    var = np.maximum(var, floor)
    counts = sm.joint_counts
    rows = counts.sum(axis=1, keepdims=True)
    trans = np.where(rows > 0, counts / np.where(rows > 0, rows, 1.0), 1.0 / cfg.k)
    init = gamma[0] / gamma[0].sum()
    return MarkovSwitchingParams(mu, np.sqrt(var), trans, init)


def _default_start(x: FloatArray, cfg: EMConfig) -> MarkovSwitchingParams:
    """States split by the size of |r|: state j gets the j-th slice of days ranked by |r|."""
    order = np.argsort(np.abs(x - x.mean()))
    parts = np.array_split(order, cfg.k)
    mu = np.array([x[p].mean() for p in parts])
    sd = np.array([max(float(x[p].std()), float(x.std()) * 0.1) for p in parts])
    return MarkovSwitchingParams(mu, sd, _sticky(cfg.k, cfg.stay))


def _sticky(k: int, stay: float) -> FloatArray:
    if k == 1:
        return np.ones((1, 1))
    p = np.full((k, k), (1.0 - stay) / (k - 1))
    np.fill_diagonal(p, stay)
    return p


def _random_start(x: FloatArray, cfg: EMConfig, rng: np.random.Generator) -> MarkovSwitchingParams:
    sd = float(x.std()) * np.sort(np.exp(rng.uniform(-1.0, 1.0, cfg.k)))
    mu = x.mean() + rng.normal(0.0, 0.1, cfg.k) * sd
    stay = rng.uniform(0.9, 0.995)
    return MarkovSwitchingParams(mu, sd, _sticky(cfg.k, stay))


def em_from(
    returns: npt.ArrayLike, start: MarkovSwitchingParams, cfg: EMConfig | None = None
) -> MarkovSwitchingFit:
    """Run EM from one starting point until the relative likelihood change is below tol."""
    cfg = cfg or EMConfig(k=start.k)
    if start.k != cfg.k:
        raise InvalidParameterError(f"start has {start.k} states, config says {cfg.k}")
    x = check_returns(returns, max(10, 2 * cfg.k))
    floor = cfg.var_floor * float(x.var())
    params, converged = start, False
    path: list[float] = []
    for _ in range(cfg.max_iter):
        filt = hamilton_filter(x, params)
        ll = filt.loglik
        if not np.isfinite(ll):
            raise RegimeEstimationError("log-likelihood is not finite")
        if path and abs(ll - path[-1]) <= cfg.tol * abs(ll):
            path.append(ll)
            converged = True
            break
        path.append(ll)
        params = _m_step(x, kim_smoother(filt, params), floor, cfg)
    else:
        path.append(hamilton_filter(x, params).loglik)
    return MarkovSwitchingFit(
        params.sorted_by_variance(), path[-1], x.size, len(path) - 1, converged, np.array(path)
    )


def fit_markov_switching(
    returns: npt.ArrayLike,
    cfg: EMConfig | None = None,
    start: MarkovSwitchingParams | None = None,
) -> MarkovSwitchingFit:
    """Fit by EM and keep the start with the highest likelihood; states sorted by variance.

    With ``start`` given (a warm start from the previous refit) only that start is run.
    Otherwise the |r|-ranked start plus ``cfg.n_starts`` seeded random ones are tried.
    Raises RegimeEstimationError if every start fails.
    """
    cfg = cfg or EMConfig()
    x = check_returns(returns, max(10, 2 * cfg.k))
    if start is not None:
        return em_from(x, start, cfg)
    rng = np.random.default_rng(cfg.seed)
    starts = [_default_start(x, cfg)] + [_random_start(x, cfg, rng) for _ in range(cfg.n_starts)]
    best: MarkovSwitchingFit | None = None
    errors: list[str] = []
    for s in starts:
        try:
            fit = em_from(x, s, cfg)
        except RegimeEstimationError as err:
            errors.append(str(err))
            continue
        if best is None or fit.loglik > best.loglik:
            best = fit
    if best is None:
        raise RegimeEstimationError("every EM start failed: " + "; ".join(errors))
    if not best.converged:
        log.warning("EM stopped after %d iterations without converging", best.n_iter)
    return best
