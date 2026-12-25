"""Change points in the mean and variance of daily returns: PELT (offline) and Bayesian online
change-point detection (real time). Both are descriptive in this pillar (ADR-0080): they date
breaks, they are never traded.

**PELT** (Killick, Fearnhead and Eckley 2012) finds the segmentation that minimises

    sum over segments of C(segment) + penalty * (number of changes)

exactly, in close to linear time. The Gaussian cost for a change in mean and variance is
C = n ln(sigma_hat^2), twice the negative log-likelihood up to a constant, with sigma_hat^2
the segment's maximum-likelihood variance (floored). The default penalty is 3 ln(T): BIC with
three parameters per change (its day, the new mean and the new variance). With this cost,
pruning with K = 0 is exact.

**BOCPD** (Adams and MacKay 2007) tracks the posterior of the run length r_t, the days since
the last change, with a constant hazard 1/lambda and a Normal-Gamma prior on each segment's
mean and precision (unknown mean and variance, conjugate). The predictive density of the next
return given a run is a Student t. Run lengths above ``max_run`` are merged into the top cell,
which bounds the cost per day. An **alarm** is raised on day t when the most probable run
length falls by at least ``min_drop`` from the day before: the model has decided the old
segment ended, and t minus the new run length estimates when. The most probable run length
can flicker for a few days after a weak change, so a drop whose implied start is within
``min_gap`` days of the last alarm's implied start is the same break and raises no new alarm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from quant_research.errors import InvalidParameterError
from quant_research.regimes.base import FloatArray, IntArray, check_returns


@dataclass(frozen=True)
class PeltConfig:
    """``penalty`` per change (None: 3 ln T), ``min_size`` fewest days in a segment,
    ``var_floor`` smallest segment variance as a fraction of the whole sample's."""

    penalty: float | None = None
    min_size: int = 10
    var_floor: float = 1e-3

    def __post_init__(self) -> None:
        if self.penalty is not None and self.penalty < 0:
            raise InvalidParameterError("penalty must be non-negative")
        if self.min_size < 2:
            raise InvalidParameterError("min_size must be at least 2 (a variance needs two days)")
        if not 0 < self.var_floor < 1:
            raise InvalidParameterError("var_floor must be in (0, 1)")


class _GaussCost:
    """C(a, b) for the segment x[a:b], from cumulative sums (vectorised over a)."""

    def __init__(self, x: FloatArray, floor_frac: float) -> None:
        self.s1 = np.concatenate([[0.0], np.cumsum(x)])
        self.s2 = np.concatenate([[0.0], np.cumsum(x * x)])
        self.floor = floor_frac * float(x.var())

    def __call__(self, a: IntArray, b: int) -> FloatArray:
        n = (b - a).astype(np.float64)
        m = (self.s1[b] - self.s1[a]) / n
        var = (self.s2[b] - self.s2[a]) / n - m * m
        return np.asarray(n * np.log(np.maximum(var, self.floor)))


def _penalty(cfg: PeltConfig, n: int) -> float:
    return 3.0 * math.log(n) if cfg.penalty is None else cfg.penalty


def pelt(returns: npt.ArrayLike, cfg: PeltConfig | None = None) -> list[int]:
    """Change days (the first day of each new segment), in increasing order."""
    cfg = cfg or PeltConfig()
    x = check_returns(returns, 2 * cfg.min_size)
    n, beta, ms = x.size, _penalty(cfg, x.size), cfg.min_size
    cost = _GaussCost(x, cfg.var_floor)
    best = np.full(n + 1, np.inf)
    best[0] = -beta
    last = np.zeros(n + 1, dtype=np.int64)
    alive = np.array([0], dtype=np.int64)
    for t in range(ms, n + 1):
        new = t - ms
        if new >= ms:
            alive = np.append(alive, new)
        total = best[alive] + cost(alive, t)
        i = int(np.argmin(total))
        best[t], last[t] = total[i] + beta, alive[i]
        alive = alive[total <= best[t]]  # K = 0: a candidate that cannot win now never will
    return _backtrack(last, n)


def optimal_partitioning(returns: npt.ArrayLike, cfg: PeltConfig | None = None) -> list[int]:
    """The same objective by the plain O(T^2) dynamic programme, without pruning. Kept as the
    known answer PELT must reproduce exactly."""
    cfg = cfg or PeltConfig()
    x = check_returns(returns, 2 * cfg.min_size)
    n, beta, ms = x.size, _penalty(cfg, x.size), cfg.min_size
    cost = _GaussCost(x, cfg.var_floor)
    best = np.full(n + 1, np.inf)
    best[0] = -beta
    last = np.zeros(n + 1, dtype=np.int64)
    for t in range(ms, n + 1):
        cand = np.array([0] + list(range(ms, t - ms + 1)), dtype=np.int64)
        total = best[cand] + cost(cand, t)
        i = int(np.argmin(total))
        best[t], last[t] = total[i] + beta, cand[i]
    return _backtrack(last, n)


def _backtrack(last: IntArray, n: int) -> list[int]:
    out: list[int] = []
    t = n
    while t > 0:
        t = int(last[t])
        if t > 0:
            out.append(t)
    return sorted(out)


@dataclass(frozen=True)
class BocpdConfig:
    """Hazard ``1 / hazard_days`` per day. Normal-Gamma prior: mean ``mu0`` with ``kappa0``
    pseudo-days, precision with shape ``alpha0`` and a prior variance guess ``var0`` (decimal
    daily returns squared), so beta0 = alpha0 * var0. ``max_run`` caps the run lengths kept;
    ``min_drop`` is the fall in the most probable run length that raises an alarm, and
    ``min_gap`` the days by which its implied start must differ from the last alarm's."""

    var0: float
    hazard_days: float = 250.0
    mu0: float = 0.0
    kappa0: float = 1.0
    alpha0: float = 1.0
    max_run: int = 1000
    min_drop: int = 10
    min_gap: int = 21

    def __post_init__(self) -> None:
        if not (self.var0 > 0 and self.hazard_days > 1 and self.kappa0 > 0 and self.alpha0 > 0):
            raise InvalidParameterError("need var0 > 0, hazard_days > 1, kappa0 > 0, alpha0 > 0")
        if self.max_run < 2 or self.min_drop < 1 or self.min_gap < 1:
            raise InvalidParameterError("need max_run >= 2, min_drop >= 1 and min_gap >= 1")


@dataclass(frozen=True)
class BocpdResult:
    """``map_run[t]``: most probable run length after day t; ``alarms``: alarm days;
    ``log_pred[t]``: log predictive density of day t's return given the days before."""

    map_run: IntArray
    alarms: list[int]
    log_pred: FloatArray


def _student_logpdf(x: float, mu: FloatArray, kappa: FloatArray, alpha: FloatArray,
                    beta: FloatArray) -> FloatArray:  # fmt: skip
    scale2 = beta * (kappa + 1.0) / (alpha * kappa)
    nu = 2.0 * alpha
    z2 = (x - mu) ** 2 / (nu * scale2)
    return np.asarray(
        gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * math.pi * scale2)
        - (nu + 1) / 2 * np.log1p(z2)
    )  # fmt: skip


def bocpd(returns: npt.ArrayLike, cfg: BocpdConfig) -> BocpdResult:
    """Run the online detector. Day t's output uses returns[: t + 1] only."""
    x = check_returns(returns, 1, need_variance=False)
    lh, l1h = -math.log(cfg.hazard_days), math.log1p(-1.0 / cfg.hazard_days)
    beta0 = cfg.alpha0 * cfg.var0
    # sufficient statistics per run length, index r = days in the current run
    mu, kappa = np.array([cfg.mu0]), np.array([cfg.kappa0])
    alpha, beta = np.array([cfg.alpha0]), np.array([beta0])
    log_r = np.array([0.0])
    map_run = np.empty(x.size, dtype=np.int64)
    log_pred = np.empty(x.size)
    for t, xt in enumerate(x):
        lp = _student_logpdf(float(xt), mu, kappa, alpha, beta)
        joint = log_r + lp
        grow, cp = joint + l1h, _lse(joint) + lh
        log_r = np.concatenate([[cp], grow])
        mu_new = (kappa * mu + xt) / (kappa + 1.0)
        beta = np.concatenate([[beta0], beta + kappa * (xt - mu) ** 2 / (2.0 * (kappa + 1.0))])
        mu = np.concatenate([[cfg.mu0], mu_new])
        kappa = np.concatenate([[cfg.kappa0], kappa + 1.0])
        alpha = np.concatenate([[cfg.alpha0], alpha + 0.5])
        if log_r.size > cfg.max_run + 1:  # merge the oldest runs into the top cell
            log_r[cfg.max_run] = _lse(log_r[cfg.max_run :])
            log_r, mu, kappa = (
                log_r[: cfg.max_run + 1],
                mu[: cfg.max_run + 1],
                kappa[: cfg.max_run + 1],
            )
            alpha, beta = alpha[: cfg.max_run + 1], beta[: cfg.max_run + 1]
        norm = _lse(log_r)
        log_pred[t] = norm
        log_r = log_r - norm
        map_run[t] = int(np.argmax(log_r))
    return BocpdResult(map_run, _alarms(map_run, cfg.min_drop, cfg.min_gap), log_pred)


def _lse(a: FloatArray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.exp(a - m).sum()))


def _alarms(map_run: IntArray, min_drop: int, min_gap: int) -> list[int]:
    drop = np.flatnonzero(np.diff(map_run, prepend=map_run[:1]) <= -min_drop)
    out: list[int] = []
    last_start = -(10**9)
    for t in drop:
        start = int(t - map_run[t])  # the day the new segment is thought to have begun
        if start - last_start >= min_gap:  # flickers pointing at the same break count once
            out.append(int(t))
            last_start = start
    return out
