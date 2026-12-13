"""Treasury curve tools for bond carry and roll-down (Koijen, Moskowitz, Pedersen and Vrugt
2018): linear interpolation of the curve, par-bond duration and price, carry and roll-down.

Yields are decimal fractions per annum (0.05 = 5%), maturities and horizons in years.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant_research.errors import InvalidParameterError, MisalignedDataError

FloatArray = npt.NDArray[np.float64]
FREQ = 2  # Treasury coupons are semiannual


def interpolate(curve: pd.DataFrame, at: float) -> pd.Series:
    """Yield at maturity ``at`` on each date, linear in maturity between the curve's columns
    (maturities in years). Missing points are skipped, so a date interpolates between the
    nearest maturities it has. No extrapolation: NaN where ``at`` is outside the maturities
    available that day."""
    mats = np.asarray(curve.columns, dtype=float)
    if not np.all(np.diff(mats) > 0):
        raise MisalignedDataError("curve columns must be increasing maturities")
    if not mats[0] <= at <= mats[-1]:
        raise InvalidParameterError(f"maturity {at} outside the curve [{mats[0]}, {mats[-1]}]")
    values = curve.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for i, row in enumerate(values):
        ok = ~np.isnan(row)
        if ok.any() and mats[ok][0] <= at <= mats[ok][-1]:
            out[i] = np.interp(at, mats[ok], row[ok])
    return pd.Series(out, index=curve.index)


def par_duration(y: npt.ArrayLike, maturity: float) -> FloatArray:
    """Modified duration of a par bond with semiannual coupons: (1 - (1 + y/2)^(-2n)) / y,
    with its limit n at y = 0."""
    if maturity <= 0:
        raise InvalidParameterError(f"maturity must be positive, got {maturity}")
    ya = np.asarray(y, dtype=float)
    small = np.abs(ya) < 1e-10
    safe = np.where(small, 1.0, ya)
    d = (1.0 - (1.0 + safe / FREQ) ** (-FREQ * maturity)) / safe
    return np.where(small, maturity, d)


def bond_price(coupon: float, maturity: float, y: float) -> float:
    """Dirty price per 1 of face of a bond paying ``coupon / 2`` twice a year until
    ``maturity``, discounted at yield ``y`` compounded semiannually (fractional periods by
    the same compounding). A par bond on a coupon date is priced at 1."""
    if maturity <= 0:
        raise InvalidParameterError(f"maturity must be positive, got {maturity}")
    k = np.arange(int(np.ceil(maturity * FREQ - 1e-9)))
    times = maturity - k / FREQ  # coupon dates counted back from maturity
    times = times[times > 1e-12]
    flows = np.full(len(times), coupon / FREQ)
    flows[0] += 1.0  # the latest time is maturity: principal
    return float(np.sum(flows * (1.0 + y / FREQ) ** (-FREQ * times)))


def carry_rolldown(curve: pd.DataFrame, maturity: float, rf: pd.Series, horizon: float,
                   duration: str = "par") -> pd.Series:  # fmt: skip
    """Expected excess return over ``horizon`` if the curve stays where it is:
    (y_n - r_f) h + D (y_n - y_{n-h}), with D the duration of the bond after the horizon:
    ``par`` (modified duration of a par bond of maturity n - h) or ``zero`` (n - h)."""
    if not 0 < horizon < maturity:
        raise InvalidParameterError(f"horizon must be in (0, {maturity}), got {horizon}")
    if not rf.index.equals(curve.index):
        raise MisalignedDataError("rf must share the curve's dates")
    y_n, y_short = interpolate(curve, maturity), interpolate(curve, maturity - horizon)
    rest = maturity - horizon
    if duration == "par":
        d = pd.Series(par_duration(y_short.to_numpy(), rest), index=curve.index)
    elif duration == "zero":
        d = pd.Series(rest, index=curve.index)
    else:
        raise InvalidParameterError(f"duration must be 'par' or 'zero', got {duration!r}")
    return (y_n - rf) * horizon + d * (y_n - y_short)
