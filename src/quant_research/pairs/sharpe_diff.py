"""Test whether two strategies have the same Sharpe ratio (Ledoit and Wolf 2008).

For two return series a_t, b_t observed on the same days, the difference of per-period Sharpe
ratios is a smooth function f of u = (E a, E b, E a^2, E b^2):

    Delta = mu_a / sqrt(g_a - mu_a^2) - mu_b / sqrt(g_b - mu_b^2).

By the delta method, se(Delta_hat) = sqrt(grad f' Psi grad f / T), with Psi the long-run
covariance of y_t = (a_t, b_t, a_t^2, b_t^2). Returns are serially dependent and fat tailed,
so Ledoit and Wolf studentise and bootstrap:

1. On the data: Psi from a Bartlett (Newey-West) kernel with lag equal to the block length.
2. Draw circular blocks of length l, giving K = T // l blocks per resample. On each resample,
   Psi* = (1/K) sum_j zeta_j zeta_j' with zeta_j = l^(-1/2) sum over block j of (y*_t - ybar*),
   the estimator that matches the block structure (Goetze and Kuensch 1996).
3. p-value = (1 + #{|Delta* - Delta_hat| / se* >= |Delta_hat| / se}) / (1 + reps).

The test is two-sided. Inputs are per-period returns (for example daily); Sharpe ratios are
reported per period, not annualised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError, MissingValuesError

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SharpeDifference:
    sharpe_a: float  # per period
    sharpe_b: float
    difference: float  # sharpe_a - sharpe_b
    se: float  # HAC standard error of the difference
    p_value: float  # two-sided, studentised circular block bootstrap
    reps: int
    block: int


def _moments(y: FloatArray) -> tuple[float, FloatArray]:
    """Difference of Sharpe ratios and its gradient at the sample moments of y (T x 4)."""
    ma, mb, ga, gb = y.mean(axis=0)
    va, vb = ga - ma * ma, gb - mb * mb
    if not (va > 0 and vb > 0):
        raise InvalidParameterError("a series has zero variance; its Sharpe ratio is undefined")
    grad = np.array([ga / va**1.5, -gb / vb**1.5, -ma / (2 * va**1.5), mb / (2 * vb**1.5)])
    return float(ma / np.sqrt(va) - mb / np.sqrt(vb)), grad


def _bartlett(y: FloatArray, lag: int) -> FloatArray:
    e = y - y.mean(axis=0)
    t = len(e)
    psi = e.T @ e / t
    for j in range(1, min(lag, t - 1) + 1):
        g = e[j:].T @ e[:-j] / t
        psi += (1.0 - j / (lag + 1.0)) * (g + g.T)
    return np.asarray(psi, dtype=float)


def _block_psi(y: FloatArray, block: int) -> FloatArray:
    e = y - y.mean(axis=0)
    zeta = e.reshape(-1, block, e.shape[1]).sum(axis=1) / np.sqrt(block)
    return np.asarray(zeta.T @ zeta / len(zeta), dtype=float)


def _se(grad: FloatArray, psi: FloatArray, t: int) -> float:
    v = float(grad @ psi @ grad)
    return float(np.sqrt(max(v, 0.0) / t))


def sharpe_difference(
    a: npt.ArrayLike, b: npt.ArrayLike, block: int = 10, reps: int = 1000, seed: int = 0
) -> SharpeDifference:
    """Ledoit-Wolf test of H0: Sharpe(a) = Sharpe(b) on paired per-period returns."""
    ra, rb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if ra.shape != rb.shape or ra.ndim != 1:
        raise InvalidParameterError("a and b must be 1-d and the same length")
    if not (np.isfinite(ra).all() and np.isfinite(rb).all()):
        raise MissingValuesError("returns contain NaN or infinite values")
    if block < 1 or reps < 1:
        raise InvalidParameterError("block and reps must be at least 1")
    t = len(ra)
    if t // block < 2:
        raise InvalidParameterError("need at least two blocks of data")
    y = np.column_stack([ra, rb, ra * ra, rb * rb])
    diff, grad = _moments(y)
    se = _se(grad, _bartlett(y, block), t)
    sa, sb = (float(r.mean() / r.std()) for r in (ra, rb))
    if np.array_equal(ra, rb) or se == 0.0:
        return SharpeDifference(sa, sb, diff, se, 1.0, reps, block)

    stat = abs(diff) / se
    k = t // block
    n = k * block
    rng = np.random.default_rng(seed)
    offsets = np.arange(block)
    hits = 0
    for _ in range(reps):
        starts = rng.integers(0, t, size=k)
        ys = y[(starts[:, None] + offsets[None, :]).ravel() % t]
        try:
            d_star, g_star = _moments(ys)
        except InvalidParameterError:
            hits += 1  # a degenerate resample counts against rejecting
            continue
        se_star = _se(g_star, _block_psi(ys, block), n)
        if se_star == 0.0 or abs(d_star - diff) / se_star >= stat:
            hits += 1
    return SharpeDifference(sa, sb, diff, se, (hits + 1) / (reps + 1), reps, block)
