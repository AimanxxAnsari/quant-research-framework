"""Yield-curve PCA factor scores, reusing ``pairs.pca.fit_curve_pca``.

Loadings come from the covariance of daily yield changes (Litterman and Scheinkman 1991). The
scores of a curve are its demeaned yields projected on the loadings: level, slope and curvature
when k = 3. Units are those of the yields.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from quant_research.errors import MisalignedDataError
from quant_research.pairs.pca import CurvePCA, fit_curve_pca

FloatArray = npt.NDArray[np.float64]

__all__ = ["CurvePCA", "fit_curve_pca", "pca_scores"]


def pca_scores(yields: npt.ArrayLike, fit: CurvePCA) -> FloatArray:
    """(days, k) scores (y - mean) W of each curve on the fitted loadings."""
    y = np.asarray(yields, dtype=float)
    if y.ndim != 2 or y.shape[1] != fit.loadings.shape[0]:
        raise MisalignedDataError("yields must have one column per tenor of the fit")
    out: FloatArray = (y - fit.mean) @ fit.loadings
    return out
