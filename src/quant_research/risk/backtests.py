"""VaR and ES backtests (conventions in base.py: VaR and ES are positive losses).

Coverage and clustering of VaR breaches, with I_t = 1[r_t < -VaR_t] and p = 1 - level:

    Kupiec (1995)            LR_pof = -2 ln[ L(p) / L(p_hat) ]                   chi2(1)
    Christoffersen (1998)    LR_ind: first-order Markov chain against independence chi2(1)
                             LR_cc = LR_pof + LR_ind                             chi2(2)
    Engle-Manganelli (2004)  DQ: regress I_t - p on a constant, ``lags`` lagged values of
                             (I - p) and VaR_t; DQ = b' X'X b / (p (1 - p))      chi2(lags + 2)
                             or, since the chi-square law over-rejects in finite samples, a
                             p-value from iid Bernoulli(p) hit sequences with the same VaR
                             path as the regressor (``dq_test_simulated``)
    Basel (1996)             traffic light from the binomial CDF of the breach count:
                             green below 95%, red from 99.99%, yellow in between

Expected shortfall:

    Acerbi and Szekely (2014) Z2 = sum_t r_t I_t / (T p ES_t) + 1, with I_t at the ES level.
        E[Z2] = 0 when VaR and ES are right; negative values mean risk is underestimated.
        The p-value is the share of Z2 values simulated under the forecast's own predictive
        law that fall at or below the observed one (one-sided).
    Fissler-Ziegel FZ0 loss (Patton, Ziegel and Chen 2019), with v = -VaR and e = -ES:
        L = -1 / (p e) * 1[y <= v] (v - y) + v / e + ln(-e) - 1
        Lower is better; a Diebold-Mariano test on loss differences compares two models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import special, stats

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.risk.base import FloatArray, check_level
from quant_research.vol.evaluate import DMResult, diebold_mariano

IntArray = npt.NDArray[np.int64]
Zone = Literal["green", "yellow", "red"]
GREEN_BELOW = 0.95  # Basel Committee (1996): cumulative binomial probability bounds
RED_FROM = 0.9999


@dataclass(frozen=True)
class TestResult:
    """A likelihood-ratio or Wald statistic, its degrees of freedom and p-value."""

    stat: float
    df: int
    p_value: float


def _pair(returns: npt.ArrayLike, risk: npt.ArrayLike, what: str) -> tuple[FloatArray, FloatArray]:
    r = np.asarray(returns, dtype=np.float64)
    v = np.asarray(risk, dtype=np.float64)
    if r.ndim != 1 or r.shape != v.shape:
        raise MisalignedDataError(f"returns and {what} must be one-dimensional and the same length")
    if r.size == 0:
        raise EmptySeriesError("no forecasts to backtest")
    if not (np.isfinite(r).all() and np.isfinite(v).all()):
        raise MissingValuesError(f"returns and {what} must be finite (drop empty forecast blocks)")
    if np.any(v <= 0):
        raise InvalidParameterError(f"{what} must be positive (a loss threshold)")
    return r, v


def hits(returns: npt.ArrayLike, var: npt.ArrayLike) -> IntArray:
    """Breach indicators I_t = 1[r_t < -VaR_t]."""
    r, v = _pair(returns, var, "var")
    return (r < -v).astype(np.int64)


def _check_hits(h: npt.ArrayLike) -> IntArray:
    x = np.asarray(h)
    if x.ndim != 1 or x.size < 2:
        raise EmptySeriesError("need at least two hit indicators")
    if not np.isin(x, (0, 1)).all():
        raise InvalidParameterError("hits must be 0 or 1")
    return x.astype(np.int64)


def _bernoulli_ll(n1: float, n0: float, q: float) -> float:
    """n1 ln q + n0 ln(1 - q), with 0 ln 0 = 0."""
    return float(special.xlogy(n1, q) + special.xlog1py(n0, -q))


def kupiec(h: npt.ArrayLike, level: float) -> TestResult:
    """Proportion of failures: is the breach rate equal to 1 - level?"""
    x, p = _check_hits(h), 1.0 - check_level(level)
    n1 = float(x.sum())
    n0 = x.size - n1
    lr = -2.0 * (_bernoulli_ll(n1, n0, p) - _bernoulli_ll(n1, n0, n1 / x.size))
    lr = max(lr, 0.0)
    return TestResult(lr, 1, float(stats.chi2.sf(lr, 1)))


def christoffersen_independence(h: npt.ArrayLike) -> TestResult:
    """Do breaches cluster? Markov chain with pi01 = P(hit | no hit), pi11 = P(hit | hit)."""
    x = _check_hits(h)
    prev, cur = x[:-1], x[1:]
    n01 = float(np.sum((prev == 0) & (cur == 1)))
    n00 = float(np.sum((prev == 0) & (cur == 0)))
    n11 = float(np.sum((prev == 1) & (cur == 1)))
    n10 = float(np.sum((prev == 1) & (cur == 0)))
    pi = (n01 + n11) / cur.size
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    l1 = _bernoulli_ll(n01, n00, pi01) + _bernoulli_ll(n11, n10, pi11)
    lr = max(-2.0 * (_bernoulli_ll(n01 + n11, n00 + n10, pi) - l1), 0.0)
    return TestResult(lr, 1, float(stats.chi2.sf(lr, 1)))


def christoffersen_cc(h: npt.ArrayLike, level: float) -> TestResult:
    """Conditional coverage: right breach rate and no first-order clustering, jointly."""
    lr = kupiec(h, level).stat + christoffersen_independence(h).stat
    return TestResult(lr, 2, float(stats.chi2.sf(lr, 2)))


def dq_test(returns: npt.ArrayLike, var: npt.ArrayLike, level: float, lags: int = 4) -> TestResult:
    """Engle-Manganelli dynamic quantile test (out-of-sample form, VaR as a regressor)."""
    r, v = _pair(returns, var, "var")
    p = 1.0 - check_level(level)
    if lags < 1:
        raise InvalidParameterError("lags must be at least 1")
    if r.size < 10 * (lags + 2):
        raise EmptySeriesError(f"need at least {10 * (lags + 2)} forecasts for the DQ test")
    y = (r < -v).astype(np.float64) - p
    cols = [np.ones(r.size - lags)] + [y[lags - k : r.size - k] for k in range(1, lags + 1)]
    x = np.column_stack([*cols, v[lags:]])
    target = y[lags:]
    beta, *_ = np.linalg.lstsq(x, target, rcond=None)
    stat = float(beta @ (x.T @ x) @ beta) / (p * (1.0 - p))
    df = lags + 2
    return TestResult(stat, df, float(stats.chi2.sf(stat, df)))


def _dq_design(y: FloatArray, v: FloatArray, lags: int) -> FloatArray:
    """Regressors (batch, n - lags, lags + 2): constant, lagged y and VaR. ``y`` is (batch, n)."""
    n = y.shape[1]
    b = y.shape[0]
    cols = [np.ones((b, n - lags))] + [y[:, lags - k : n - k] for k in range(1, lags + 1)]
    cols.append(np.broadcast_to(v[lags:], (b, n - lags)))
    return np.stack(cols, axis=2)


def dq_stats(y: npt.ArrayLike, var: npt.ArrayLike, level: float, lags: int = 4) -> FloatArray:
    """DQ statistic for each row of ``y`` = I - p (batch, days), with the same VaR path.

    Written as (X'y)' (X'X)^+ (X'y) / (p (1 - p)), which equals b' X'X b with b the least
    squares fit, and stays defined (pseudo-inverse) when a row has no hits and X'X is singular.
    """
    yy = np.atleast_2d(np.asarray(y, dtype=np.float64))
    v = np.asarray(var, dtype=np.float64)
    p = 1.0 - check_level(level)
    if v.ndim != 1 or yy.shape[1] != v.size:
        raise MisalignedDataError("y must be (batch, days) with one VaR per day")
    x = _dq_design(yy, v, lags)
    target = yy[:, lags:]
    xtx = np.einsum("bni,bnj->bij", x, x)
    xty = np.einsum("bni,bn->bi", x, target)
    sol = np.einsum("bij,bj->bi", np.linalg.pinv(xtx, hermitian=True), xty)
    return np.asarray(np.einsum("bi,bi->b", xty, sol) / (p * (1.0 - p)), dtype=np.float64)


def dq_test_simulated(
    returns: npt.ArrayLike,
    var: npt.ArrayLike,
    level: float,
    rng: np.random.Generator,
    lags: int = 4,
    sims: int = 10_000,
    batch: int = 100,
) -> TestResult:
    """DQ with a simulated p-value: the share of ``sims`` statistics from iid Bernoulli(p) hit
    sequences, regressed on the realised VaR path, at or above the observed one."""
    r, v = _pair(returns, var, "var")
    p = 1.0 - check_level(level)
    if lags < 1:
        raise InvalidParameterError("lags must be at least 1")
    if r.size < 10 * (lags + 2):
        raise EmptySeriesError(f"need at least {10 * (lags + 2)} forecasts for the DQ test")
    if sims < 100 or batch < 1:
        raise InvalidParameterError("need at least 100 simulations and a positive batch")
    observed = float(dq_stats((r < -v).astype(np.float64) - p, v, level, lags)[0])
    above = 0
    for lo in range(0, sims, batch):
        k = min(batch, sims - lo)
        y = (rng.random((k, r.size)) < p).astype(np.float64) - p
        above += int(np.sum(dq_stats(y, v, level, lags) >= observed - 1e-12))
    return TestResult(observed, lags + 2, (above + 1) / (sims + 1))


def traffic_light(n_hits: int, n_obs: int, level: float = 0.99) -> Zone:
    """Basel zone from the binomial CDF; at 250 days and 99%: green 0-4, yellow 5-9, red 10+."""
    if n_obs < 1 or not 0 <= n_hits <= n_obs:
        raise InvalidParameterError("need n_obs >= 1 and 0 <= n_hits <= n_obs")
    cdf = float(stats.binom.cdf(n_hits, n_obs, 1.0 - check_level(level)))
    if cdf < GREEN_BELOW:
        return "green"
    return "yellow" if cdf < RED_FROM else "red"


# ------------------------------------------------------------------ expected shortfall


def _es_inputs(
    returns: npt.ArrayLike, var: npt.ArrayLike, es: npt.ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    r, v = _pair(returns, var, "var")
    _, e = _pair(returns, es, "es")
    if np.any(e < v - 1e-12):
        raise InvalidParameterError("ES must be at least VaR at the same level")
    return r, v, e


def z2_stat(returns: npt.ArrayLike, var: npt.ArrayLike, es: npt.ArrayLike, level: float) -> float:
    """Acerbi-Szekely Z2 for VaR and ES at the same ``level`` (0 when right, < 0 when low)."""
    r, v, e = _es_inputs(returns, var, es)
    p = 1.0 - check_level(level)
    return float(np.sum(r * (r < -v) / e) / (r.size * p) + 1.0)


def z2_null(
    draws: npt.ArrayLike, var: npt.ArrayLike, es: npt.ArrayLike, level: float
) -> FloatArray:
    """Z2 for each row of ``draws`` (simulations, days): returns drawn from the forecasts'
    own predictive laws, which gives the null distribution of the statistic."""
    d = np.asarray(draws, dtype=np.float64)
    v, e = np.asarray(var, dtype=np.float64), np.asarray(es, dtype=np.float64)
    _es_inputs(np.zeros(v.shape), v, e)  # same checks on VaR and ES as the other ES tests
    if d.ndim != 2 or d.shape[1] != v.size:
        raise MisalignedDataError("draws must be (simulations, days) with one column per forecast")
    p = 1.0 - check_level(level)
    return np.asarray(np.sum(d * (d < -v) / e, axis=1) / (v.size * p) + 1.0, dtype=np.float64)


def z2_test(observed: float, null: npt.ArrayLike) -> float:
    """One-sided p-value: share of simulated Z2 at or below the observed value."""
    z = np.asarray(null, dtype=np.float64)
    if z.ndim != 1 or z.size < 100:
        raise EmptySeriesError("need at least 100 simulated Z2 values")
    return float((np.sum(z <= observed) + 1) / (z.size + 1))


def fz0_loss(
    returns: npt.ArrayLike, var: npt.ArrayLike, es: npt.ArrayLike, level: float
) -> FloatArray:
    """FZ0 loss per day for VaR and ES at the same ``level`` (lower is better)."""
    r, v, e = _es_inputs(returns, var, es)
    p = 1.0 - check_level(level)
    vq, eq = -v, -e  # negative quantile and ES, e <= v < 0, as in Patton et al.
    loss = -((r <= vq) * (vq - r)) / (p * eq) + vq / eq + np.log(-eq) - 1.0
    return np.asarray(loss, dtype=np.float64)


def fz0_compare(
    returns: npt.ArrayLike,
    model_a: tuple[npt.ArrayLike, npt.ArrayLike],
    model_b: tuple[npt.ArrayLike, npt.ArrayLike],
    level: float,
) -> DMResult:
    """Diebold-Mariano test on FZ0 losses of two (VaR, ES) forecasts. ``mean_diff`` > 0 means
    model b scores better. Its size on simulated data is measured in the Pillar 9 study."""
    la = fz0_loss(returns, model_a[0], model_a[1], level)
    lb = fz0_loss(returns, model_b[0], model_b[1], level)
    return diebold_mariano(la, lb, horizon=1)


def breach_summary(returns: npt.ArrayLike, var: npt.ArrayLike, level: float) -> dict[str, float]:
    """Breach count and rate with the Kupiec, Christoffersen and DQ p-values, for tables."""
    h = hits(returns, var)
    return {
        "breaches": float(h.sum()),
        "rate": float(h.mean()),
        "kupiec_p": kupiec(h, level).p_value,
        "ind_p": christoffersen_independence(h).p_value,
        "cc_p": christoffersen_cc(h, level).p_value,
        "dq_p": dq_test(returns, var, level).p_value,
        "expected": float(h.size * (1.0 - level)),
    }
