"""Hierarchical Risk Parity (Lopez de Prado 2016, Journal of Portfolio Management).

1. Tree clustering. Correlation distance d_ij = sqrt((1 - rho_ij) / 2). As in the paper's
   code, each asset is then described by its column of distances and the assets are clustered
   by single linkage on the Euclidean distance between those columns.
2. Quasi-diagonalisation. The leaves of the dendrogram, in order, so similar assets sit next
   to each other.
3. Recursive bisection. The ordered list is cut in half (the paper's rule, not a cut at the
   dendrogram's own splits), each half's variance is computed with inverse-variance weights
   inside it, and the parent's weight is split in inverse proportion to the halves' variances:
   alpha_left = 1 - V_left / (V_left + V_right). Repeat until single assets remain.

No matrix is inverted, so a singular covariance is fine. On a diagonal covariance the answer is
exactly inverse-variance weights.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from quant_research.portfolio.covariance import check_covariance
from quant_research.portfolio.errors import SingularCovarianceError

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def correlation_distance(cov: npt.ArrayLike) -> FloatArray:
    """sqrt((1 - rho) / 2) from a covariance with positive variances."""
    m = check_covariance(cov)
    sd = np.sqrt(np.diag(m))
    if float(sd.min()) <= 0.0:
        raise SingularCovarianceError("every asset needs a positive variance")
    rho = np.clip(m / np.outer(sd, sd), -1.0, 1.0)
    out: FloatArray = np.sqrt(np.clip(0.5 * (1.0 - rho), 0.0, None))
    return out


def quasi_diagonal_order(cov: npt.ArrayLike) -> IntArray:
    """Asset indices in dendrogram leaf order (single linkage, as described above)."""
    d = correlation_distance(cov)
    if len(d) == 1:
        return np.zeros(1, dtype=np.int64)
    link = linkage(pdist(d, metric="euclidean"), method="single")
    out: IntArray = leaves_list(link).astype(np.int64)
    return out


def _cluster_variance(m: FloatArray, items: IntArray) -> float:
    sub = m[np.ix_(items, items)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hrp_weights(cov: npt.ArrayLike) -> FloatArray:
    """HRP weights (long only, summing to one)."""
    m = check_covariance(cov)
    order = quasi_diagonal_order(m)
    w = np.ones(len(m))
    stack = [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        half = len(items) // 2
        left, right = items[:half], items[half:]
        v_l, v_r = _cluster_variance(m, left), _cluster_variance(m, right)
        alpha = 1.0 - v_l / (v_l + v_r)
        w[left] *= alpha
        w[right] *= 1.0 - alpha
        stack += [left, right]
    return w
