"""Gaussian Markov-switching mean and variance model: Hamilton filter, Kim smoother, Viterbi.

The model (Hamilton 1989), for daily log returns r_t and a hidden state s_t in {0, .., k-1}:

    r_t | s_t = j  ~  N(mu_j, sigma_j^2)
    P(s_t = j | s_{t-1} = i) = P[i, j]          (rows of P sum to one)
    P(s_0 = j) = initial[j]                     (default: the stationary distribution of P)

Three probabilities per day, all for the state on day t:

    predicted  P(s_t | r_1 .. r_{t-1})   known at the close of day t-1
    filtered   P(s_t | r_1 .. r_t)       known at the close of day t: the only one a trading
                                         or risk decision on day t may use
    smoothed   P(s_t | r_1 .. r_T)       uses every later return: description only

Every recursion runs on natural logs. A sum of probabilities is computed as
m + log(sum(exp(a - m))) with m the largest term, so nothing underflows however long the
sample. States are labelled by variance, lowest first (ADR-0081), so state 0 is the calm one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError
from quant_research.regimes.base import (
    PROB_TOL,
    FloatArray,
    IntArray,
    check_distribution,
    check_returns,
    log_safe,
)

LOG_2PI = math.log(2.0 * math.pi)


def stationary(transition: FloatArray) -> FloatArray:
    """pi with pi P = pi, solved as a linear system (more stable than an eigenvector)."""
    k = transition.shape[0]
    a = np.vstack([transition.T - np.eye(k), np.ones(k)])
    b = np.concatenate([np.zeros(k), [1.0]])
    pi, *_ = np.linalg.lstsq(a, b, rcond=None)
    pi = np.clip(pi, 0.0, None)
    return np.asarray(pi / pi.sum(), dtype=np.float64)


def _frozen(a: npt.ArrayLike) -> FloatArray:
    out = np.array(a, dtype=np.float64)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class MarkovSwitchingParams:
    """Parameters of a k-state Gaussian Markov-switching model, for decimal daily returns.

    ``means`` and ``sigmas`` are per-day means and standard deviations of the log return in
    each state; ``transition[i, j]`` is P(s_t = j | s_{t-1} = i). ``initial`` is the state
    distribution on the first day; ``None`` means the stationary distribution of
    ``transition`` (the convention statsmodels calls steady state).
    """

    means: FloatArray
    sigmas: FloatArray
    transition: FloatArray
    initial: FloatArray | None = None

    def __post_init__(self) -> None:
        mu, sd, p = _frozen(self.means), _frozen(self.sigmas), _frozen(self.transition)
        k = mu.size
        if k < 1 or mu.ndim != 1 or sd.shape != (k,) or p.shape != (k, k):
            raise InvalidParameterError("need k means, k sigmas and a k x k transition matrix")
        if not (np.isfinite(mu).all() and np.isfinite(sd).all()) or np.any(sd <= 0):
            raise InvalidParameterError("means must be finite and sigmas positive")
        if not np.isfinite(p).all() or np.any(p < 0):
            raise InvalidParameterError("transition probabilities must be finite, non-negative")
        if np.any(np.abs(p.sum(axis=1) - 1.0) > PROB_TOL * k):
            raise InvalidParameterError("each row of the transition matrix must sum to one")
        init = (
            stationary(p) if self.initial is None else check_distribution(self.initial, "initial")
        )
        if init.size != k:
            raise InvalidParameterError("initial must have one probability per state")
        for name, value in (("means", mu), ("sigmas", sd), ("transition", p)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "initial", _frozen(init))

    @property
    def start(self) -> FloatArray:
        """The first-day state distribution actually used (stationary if none was given)."""
        if self.initial is None:  # cannot happen: __post_init__ always fills it
            raise InvalidParameterError("initial distribution was never set")
        return self.initial

    @property
    def k(self) -> int:
        """Number of states."""
        return int(self.means.size)

    @property
    def variances(self) -> FloatArray:
        """Per-day variance of each state."""
        return np.asarray(self.sigmas**2, dtype=np.float64)

    @property
    def expected_durations(self) -> FloatArray:
        """Expected days spent in a state once entered, 1 / (1 - P[j, j]) (inf if absorbing)."""
        stay = np.diag(self.transition)
        with np.errstate(divide="ignore"):
            return np.asarray(1.0 / (1.0 - stay), dtype=np.float64)

    def permuted(self, order: npt.ArrayLike) -> MarkovSwitchingParams:
        """The same model with states relabelled: new state i is old state order[i]."""
        o = np.asarray(order, dtype=np.int64)
        if sorted(o.tolist()) != list(range(self.k)):
            raise InvalidParameterError(f"order must be a permutation of 0..{self.k - 1}")
        return MarkovSwitchingParams(
            self.means[o], self.sigmas[o], self.transition[np.ix_(o, o)], self.start[o]
        )

    def sorted_by_variance(self) -> MarkovSwitchingParams:
        """States relabelled so variance rises with the label (the rule of ADR-0081)."""
        return self.permuted(np.argsort(self.sigmas, kind="stable"))


def log_densities(x: FloatArray, params: MarkovSwitchingParams) -> FloatArray:
    """log N(x_t; mu_j, sigma_j^2) for every day and state, shape (T, k)."""
    z = (x[:, None] - params.means[None, :]) / params.sigmas[None, :]
    return np.asarray(-0.5 * LOG_2PI - np.log(params.sigmas)[None, :] - 0.5 * z * z)


def _log_matvec(log_v: FloatArray, mat: FloatArray) -> FloatArray:
    """log(exp(log_v) @ mat), shifted by the largest entry so nothing underflows."""
    m = float(np.max(log_v))
    with np.errstate(divide="ignore"):
        return np.asarray(m + np.log(np.exp(log_v - m) @ mat))


@dataclass(frozen=True)
class FilterResult:
    """Output of the Hamilton filter. Arrays are natural logs, shape (T, k), except
    ``loglik_obs`` (T,): the log density of each day's return given the days before it.
    ``log_next`` (k,) is log P(s_{T+1} | r_1 .. r_T): the forecast for the day after the last."""

    log_predicted: FloatArray
    log_filtered: FloatArray
    loglik_obs: FloatArray
    log_next: FloatArray

    @property
    def filtered(self) -> FloatArray:
        """P(s_t = j | r_1 .. r_t), shape (T, k)."""
        return np.asarray(np.exp(self.log_filtered))

    @property
    def predicted(self) -> FloatArray:
        """P(s_t = j | r_1 .. r_{t-1}), shape (T, k)."""
        return np.asarray(np.exp(self.log_predicted))

    @property
    def loglik(self) -> float:
        """Total log-likelihood of the sample."""
        return float(self.loglik_obs.sum())


def hamilton_filter(returns: npt.ArrayLike, params: MarkovSwitchingParams) -> FilterResult:
    """Run the Hamilton filter over decimal daily log returns.

    Row t uses returns[: t + 1] only, so cutting the sample after t never changes it.
    """
    x = check_returns(returns, 1, need_variance=False)
    dens = log_densities(x, params)
    n, k = dens.shape
    trans = params.transition
    lp, lf, ll = np.empty((n, k)), np.empty((n, k)), np.empty(n)
    prior = log_safe(params.start)
    for t in range(n):
        lp[t] = prior
        joint = prior + dens[t]
        m = float(np.max(joint))
        ll[t] = m + math.log(float(np.exp(joint - m).sum()))
        lf[t] = joint - ll[t]
        prior = _log_matvec(lf[t], trans)
    return FilterResult(lp, lf, ll, prior)


@dataclass(frozen=True)
class SmoothResult:
    """Kim smoother output. ``log_smoothed`` (T, k) is log P(s_t | r_1 .. r_T).
    ``joint_counts`` (k, k) is the expected number of i -> j moves over the sample,
    sum over t of P(s_t = i, s_{t+1} = j | r_1 .. r_T), which the EM step needs."""

    log_smoothed: FloatArray
    joint_counts: FloatArray

    @property
    def smoothed(self) -> FloatArray:
        """P(s_t = j | r_1 .. r_T), shape (T, k)."""
        return np.asarray(np.exp(self.log_smoothed))


def kim_smoother(filt: FilterResult, params: MarkovSwitchingParams) -> SmoothResult:
    """Kim (1994) backward pass on a filter result:

    P(s_t = i | all) = P(s_t = i | t) * sum_j P[i, j] P(s_{t+1} = j | all) / P(s_{t+1} = j | t)
    """
    lf, lp = filt.log_filtered, filt.log_predicted
    n, k = lf.shape
    trans = params.transition
    ls = np.empty((n, k))
    ls[-1] = lf[-1]
    # ratio[t] = log P(s_{t+1} | all) - log P(s_{t+1} | t); -inf - (-inf) cannot occur because
    # a state impossible a priori is impossible afterwards too, and those terms are masked
    ratio = np.zeros((n, k))
    for t in range(n - 2, -1, -1):
        r = _ratio(ls[t + 1], lp[t + 1])
        ratio[t + 1] = r
        ls[t] = lf[t] + _log_matvec(r, trans.T)
    with np.errstate(divide="ignore"):
        log_trans = np.log(trans)
    if n > 1:
        a = lf[:-1, :, None] + log_trans[None, :, :] + ratio[1:, None, :]
        counts = np.exp(a).sum(axis=0)
    else:
        counts = np.zeros((k, k))
    return SmoothResult(ls, np.asarray(counts, dtype=np.float64))


def _ratio(log_num: FloatArray, log_den: FloatArray) -> FloatArray:
    out = np.full(log_num.shape, -np.inf)
    ok = np.isfinite(log_den)
    out[ok] = log_num[ok] - log_den[ok]
    return out


def smooth(returns: npt.ArrayLike, params: MarkovSwitchingParams) -> SmoothResult:
    """Filter then smooth in one call."""
    return kim_smoother(hamilton_filter(returns, params), params)


def viterbi(returns: npt.ArrayLike, params: MarkovSwitchingParams) -> IntArray:
    """The single most likely state path given the whole sample (description only)."""
    x = check_returns(returns, 1, need_variance=False)
    dens = log_densities(x, params)
    n, k = dens.shape
    log_p = log_safe(params.transition)
    score = log_safe(params.start) + dens[0]
    back = np.zeros((n, k), dtype=np.int64)
    for t in range(1, n):
        cand = score[:, None] + log_p  # cand[i, j]: best path ending i, then i -> j
        back[t] = np.argmax(cand, axis=0)
        score = cand[back[t], np.arange(k)] + dens[t]
    path = np.empty(n, dtype=np.int64)
    path[-1] = int(np.argmax(score))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path
