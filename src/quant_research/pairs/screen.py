"""Pair tests and screens: the distance method, Engle-Granger and Johansen.

All inputs are log prices (or log total-return index levels), one column per asset, on a common
set of dates with no missing values.

* Distance (Gatev, Goetzmann and Rouwenhorst 2006): normalise each series to start at zero and
  rank pairs by the sum of squared differences (SSD) over the formation window. No test and no
  p-value; it assumes a hedge ratio of one, so it misses pairs whose true ratio is far from one
  and favours quiet series that happen to stay close.
* Engle-Granger (1987): regress y on x in levels, test the residual for a unit root with
  MacKinnon (2010) cointegration p-values. The result depends on which series is y. Running
  both orderings and keeping the smaller p-value is a second test in disguise and raises the
  false-positive rate; :func:`engle_granger_both` exists to measure that, not to screen with.
* Johansen (1991) trace test, our own reduced-rank regression. By default the constant is
  restricted to the cointegrating relation, which fits driftless series. statsmodels'
  ``coint_johansen(det_order=0)`` leaves it unrestricted, which assumes trending levels and
  over-rejects on driftless data. Critical values exist at 90, 95 and 99 percent only, so the
  result is a rank decision, not a p-value.

Engle-Granger uses a fixed lag (default one) so every pair gets the same test; AIC lag choice is
fifteen times slower and makes the test differ from pair to pair.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.linalg import eigh
from statsmodels.tsa.coint_tables import c_sjt
from statsmodels.tsa.stattools import coint

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)

FloatArray = npt.NDArray[np.float64]
MIN_OBS = 30
JOHANSEN_LEVELS = (0.10, 0.05, 0.01)


def _check_levels(a: npt.ArrayLike, name: str = "series") -> FloatArray:
    x = np.asarray(a, dtype=float)
    if x.shape[0] < MIN_OBS:
        raise EmptySeriesError(f"{name}: need at least {MIN_OBS} observations, got {x.shape[0]}")
    if not np.all(np.isfinite(x)):
        raise MissingValuesError(f"{name}: contains NaN or infinite values")
    flat = np.ptp(x, axis=0) == 0
    if np.any(flat):
        raise InvalidParameterError(f"{name}: a series is constant, nothing to test")
    return x


def _check_pair(y: npt.ArrayLike, x: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    ya, xa = _check_levels(y, "y"), _check_levels(x, "x")
    if ya.ndim != 1 or xa.ndim != 1 or ya.shape != xa.shape:
        raise MisalignedDataError(f"y and x must be 1-d and equal length: {ya.shape}, {xa.shape}")
    return ya, xa


def _check_frame(log_prices: pd.DataFrame) -> FloatArray:
    if log_prices.shape[1] < 2:
        raise MisalignedDataError("need at least two columns to form a pair")
    if not log_prices.columns.is_unique:
        raise MisalignedDataError("column names must be unique")
    return _check_levels(log_prices.to_numpy(dtype=float), "log_prices")


# ------------------------------------------------------------------ distance


def ssd(log_prices: pd.DataFrame) -> pd.Series:
    """Sum of squared differences between every pair of series, each normalised to start at 0.

    Returns a Series indexed by (a, b) with a before b in column order, sorted ascending (the
    closest pair first)."""
    x = _check_frame(log_prices)
    z = x - x[0]
    cols = list(log_prices.columns)
    rows = {(cols[i], cols[j]): float(np.sum((z[:, i] - z[:, j]) ** 2))
            for i, j in itertools.combinations(range(len(cols)), 2)}  # fmt: skip
    out = pd.Series(rows, name="ssd")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["a", "b"])
    return out.sort_values(kind="stable")


# ------------------------------------------------------------------ Engle-Granger


@dataclass(frozen=True)
class EngleGranger:
    """Engle-Granger result for y on x: ADF t-statistic of the residual, MacKinnon p-value, and
    the levels regression y = alpha + beta x."""

    t_stat: float
    p_value: float
    alpha: float
    beta: float


def engle_granger(y: npt.ArrayLike, x: npt.ArrayLike, lags: int = 1) -> EngleGranger:
    """Engle-Granger test of y on x with a constant and a fixed number of ADF lags."""
    if lags < 0:
        raise InvalidParameterError("lags must be zero or positive")
    ya, xa = _check_pair(y, x)
    with warnings.catch_warnings():
        # statsmodels warns when y and x are almost collinear; the p-value is still valid
        warnings.simplefilter("ignore", category=UserWarning)
        stat, p, _ = coint(ya, xa, trend="c", autolag=None, maxlag=lags)
    X = np.column_stack([np.ones_like(xa), xa])
    coef = np.linalg.lstsq(X, ya, rcond=None)[0]
    return EngleGranger(float(stat), float(p), float(coef[0]), float(coef[1]))


def engle_granger_both(y: npt.ArrayLike, x: npt.ArrayLike, lags: int = 1) -> float:
    """The smaller p-value of the two orderings (y on x, x on y). Biased: do not screen with it."""
    return min(engle_granger(y, x, lags).p_value, engle_granger(x, y, lags).p_value)


def eg_screen(log_prices: pd.DataFrame, lags: int = 1) -> pd.DataFrame:
    """Engle-Granger for every pair, with the left column as y. Sorted by p-value."""
    _check_frame(log_prices)
    rows = []
    for a, b in itertools.combinations(log_prices.columns, 2):
        r = engle_granger(log_prices[a].to_numpy(), log_prices[b].to_numpy(), lags)
        rows.append({"a": a, "b": b, "t_stat": r.t_stat, "p_value": r.p_value, "beta": r.beta})
    return pd.DataFrame(rows).sort_values("p_value", kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ Johansen

# Trace test critical values (90, 95, 99 percent) for the restricted-constant case (Johansen's
# H1*(r): the constant sits inside the cointegrating relation, no trend in the data), by
# dimension k - r. Osterwald-Lenum (1992), Table 1*. Checked against our own simulation of the
# null distribution in the tests.
OL_RESTRICTED_TRACE: dict[int, tuple[float, float, float]] = {
    1: (7.52, 9.24, 12.97),
    2: (17.85, 19.96, 24.60),
    3: (32.00, 34.91, 41.07),
    4: (49.65, 53.12, 60.16),
}
CONSTANTS = ("restricted", "unrestricted")


@dataclass(frozen=True)
class Johansen:
    """Johansen trace test. ``trace[r]`` tests rank <= r against rank > r; ``critical[r]``
    holds its 90, 95 and 99 percent critical values. ``rank`` is the number of cointegrating
    relations at the chosen level. ``vectors`` has the cointegrating vectors as columns (k
    entries, scaled so the first is 1); ``intercepts`` the constant in each relation (restricted
    case; zero otherwise)."""

    trace: FloatArray
    critical: FloatArray
    rank: int
    vectors: FloatArray
    intercepts: FloatArray


def _residualise(a: FloatArray, z: FloatArray | None) -> FloatArray:
    if z is None:
        return a
    return a - z @ np.linalg.lstsq(z, a, rcond=None)[0]


def _eigen(x: FloatArray, k_ar_diff: int, constant: str) -> tuple[FloatArray, FloatArray, int]:
    """Reduced-rank regression of the VECM (Johansen 1991). Returns the eigenvalues (largest
    first), the eigenvectors and the sample size used."""
    dx = np.diff(x, axis=0)
    n = len(dx)
    z0, z1 = dx[k_ar_diff:], x[k_ar_diff:-1]
    lagged = [dx[k_ar_diff - i : n - i] for i in range(1, k_ar_diff + 1)]
    if constant == "restricted":
        z1 = np.column_stack([z1, np.ones(len(z1))])
        z2 = np.column_stack(lagged) if lagged else None
    else:
        z2 = np.column_stack([*lagged, np.ones((len(z0), 1))])
    r0, r1 = _residualise(z0, z2), _residualise(z1, z2)
    t = len(r0)
    s00, s11, s01 = r0.T @ r0 / t, r1.T @ r1 / t, r0.T @ r1 / t
    # generalised symmetric problem: real eigenvalues in [0, 1), no complex casts
    lam, vec = eigh(s01.T @ np.linalg.solve(s00, s01), s11)
    order = np.argsort(lam)[::-1]
    return lam[order], vec[:, order], t


def _critical(dims: range, constant: str) -> FloatArray:
    if constant == "restricted":
        if max(dims) > max(OL_RESTRICTED_TRACE):
            raise MisalignedDataError(
                f"restricted-constant critical values cover up to {max(OL_RESTRICTED_TRACE)} series"
            )
        return np.array([OL_RESTRICTED_TRACE[d] for d in dims])
    return np.array([c_sjt(d, 0) for d in dims], dtype=float)


def johansen(levels: npt.ArrayLike, k_ar_diff: int = 1, level: float = 0.05,
             constant: str = "restricted") -> Johansen:  # fmt: skip
    """Johansen trace test on an (n, k) array of log prices.

    ``constant="restricted"`` (default) puts the constant in the cointegrating relation, which
    fits driftless series such as exchange rates and yields. ``"unrestricted"`` allows a linear
    trend in the levels and matches statsmodels' ``coint_johansen(det_order=0)``; on driftless
    data it rejects too often (about 12% at a nominal 5%, see docs/design/pairs.md)."""
    x = _check_levels(levels, "levels")
    if x.ndim != 2 or x.shape[1] < 2:
        raise MisalignedDataError("levels must be (n, k) with k >= 2")
    if level not in JOHANSEN_LEVELS:
        raise InvalidParameterError(f"level must be one of {JOHANSEN_LEVELS}")
    if k_ar_diff < 0:
        raise InvalidParameterError("k_ar_diff must be zero or positive")
    if constant not in CONSTANTS:
        raise InvalidParameterError(f"constant must be one of {CONSTANTS}")
    k = x.shape[1]
    lam, vec, t = _eigen(x, k_ar_diff, constant)
    lam = lam[:k]
    trace = -t * np.cumsum(np.log1p(-lam)[::-1])[::-1]
    crit = _critical(range(k, 0, -1), constant)
    passed = trace > crit[:, JOHANSEN_LEVELS.index(level)]
    # sequential testing from r = 0: the rank is the first hypothesis that is not rejected
    rank = int(np.argmin(passed)) if not passed.all() else k
    v = vec[:, :k] / np.where(np.abs(vec[0, :k]) > 1e-12, vec[0, :k], 1.0)
    intercepts = v[k] if constant == "restricted" else np.zeros(k)
    return Johansen(trace=trace, critical=crit, rank=rank, vectors=v[:k], intercepts=intercepts)
