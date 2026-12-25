"""Closed-form and sample VaR and ES for unit-variance innovations (ADR-0041).

All functions return positive loss multiples of one standard deviation, so a model with
conditional volatility sigma has VaR = sigma * var_multiple. Student-t innovations are scaled
to unit variance, z = t_nu * sqrt((nu - 2) / nu), as in the GARCH-t models of ``vol``.

    normal:  VaR_a = Phi^{-1}(a),   ES_a = phi(Phi^{-1}(a)) / (1 - a)
    t (unit variance), q = t_nu^{-1}(a), s = sqrt((nu - 2) / nu):
             VaR_a = s q,           ES_a = s * f_nu(q) / (1 - a) * (nu + q^2) / (nu - 1)
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy import stats

from quant_research.errors import EmptySeriesError, InvalidParameterError, MissingValuesError
from quant_research.risk.base import FloatArray, check_level


def _check_nu(nu: float) -> float:
    if not (math.isfinite(nu) and nu > 2.0):
        raise InvalidParameterError(f"nu must be finite and above 2 for a variance, got {nu}")
    return float(nu)


def normal_var(level: float) -> float:
    """VaR of a standard normal as a positive multiple of sigma."""
    return float(stats.norm.ppf(check_level(level)))


def normal_es(level: float) -> float:
    """ES of a standard normal: the mean loss beyond VaR at the same level."""
    a = check_level(level)
    return float(stats.norm.pdf(stats.norm.ppf(a)) / (1.0 - a))


def t_var(level: float, nu: float) -> float:
    """VaR of a unit-variance Student-t with ``nu`` degrees of freedom."""
    a, v = check_level(level), _check_nu(nu)
    return float(stats.t.ppf(a, v) * math.sqrt((v - 2.0) / v))


def t_es(level: float, nu: float) -> float:
    """ES of a unit-variance Student-t (McNeil, Frey and Embrechts, Example 2.15)."""
    a, v = check_level(level), _check_nu(nu)
    q = float(stats.t.ppf(a, v))
    raw = float(stats.t.pdf(q, v)) / (1.0 - a) * (v + q * q) / (v - 1.0)
    return raw * math.sqrt((v - 2.0) / v)


def sample_var_es(sample: npt.ArrayLike, level: float) -> tuple[float, float]:
    """VaR and ES from a sample of returns (historical or simulated), as positive losses.

    VaR is minus the linearly interpolated (1 - level) quantile, as in ``risk/var.py``; ES is
    minus the mean of the returns at or below -VaR, so ES >= VaR always holds."""
    x = np.asarray(sample, dtype=np.float64)
    a = check_level(level)
    if x.ndim != 1 or x.size == 0:
        raise EmptySeriesError("need a non-empty one-dimensional sample")
    if not np.isfinite(x).all():
        raise MissingValuesError("sample contains NaN or infinite values")
    var = -float(np.quantile(x, 1.0 - a))
    return var, -float(x[x <= -var].mean())


def sample_var_es_levels(sample: npt.ArrayLike, levels: tuple[float, ...]) -> FloatArray:
    """``sample_var_es`` for several levels: rows are levels, columns (VaR, ES)."""
    return np.array([sample_var_es(sample, lv) for lv in levels], dtype=np.float64)
