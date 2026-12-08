"""Curve analytics: spreads, roll yield, implied convenience yield and the storage test.

Input is the long futures table (``date``, ``position``, ``tau``, ``price``; plus ``delivery``
for seasonal markets). For two contracts on the same day, near (tau_1) and far (tau_2):

    roll yield         = -ln(F_2 / F_1) / (tau_2 - tau_1)            (annualised, > 0 backwardation)
    convenience yield  = r - ln(F_2 / F_1) / (tau_2 - tau_1)          (net of storage cost)

``rate`` is a continuously compounded annual rate; ``tau`` is in years.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.futures.simulate import SchwartzSmith, Season, a_tau

FloatArray = npt.NDArray[np.float64]


def spread(futures: pd.DataFrame, near: int = 1, far: int = 2) -> pd.DataFrame:
    """Per date: ln(F_far / F_near), the two times to expiry, and their delivery months."""
    if not 1 <= near < far:
        raise InvalidParameterError("need 1 <= near < far")
    for col in ("date", "position", "tau", "price"):
        if col not in futures.columns:
            raise MisalignedDataError(f"futures table lacks column {col!r}")
    pick = futures[futures["position"].isin([near, far])]
    wide = pick.pivot_table(index="date", columns="position", values=["price", "tau"],
                            aggfunc="first")  # fmt: skip
    if wide.isna().any().any() or wide.shape[1] < 4:
        raise MissingValuesError(f"positions {near} and {far} are not priced on every date")
    out = pd.DataFrame(
        {
            "log_spread": np.log(wide[("price", far)] / wide[("price", near)]),
            "tau_near": wide[("tau", near)],
            "tau_far": wide[("tau", far)],
        }
    )
    if ((out["tau_far"] - out["tau_near"]) <= 0).any():
        raise InvalidParameterError("the far contract must expire after the near one")
    if "delivery" in futures.columns:
        months = pick.pivot_table(index="date", columns="position", values="delivery",
                                  aggfunc="first")  # fmt: skip
        out["month_near"] = [d.month for d in months[near]]
        out["month_far"] = [d.month for d in months[far]]
    return out


def roll_yield(futures: pd.DataFrame, near: int = 1, far: int = 2) -> pd.Series:
    """Annualised roll yield between two curve positions (positive in backwardation)."""
    s = spread(futures, near, far)
    return pd.Series(-s["log_spread"] / (s["tau_far"] - s["tau_near"]), name="roll_yield")


def convenience_yield(futures: pd.DataFrame, rate: float, near: int = 1, far: int = 2) -> pd.Series:
    """Implied net convenience yield from the cost-of-carry relation."""
    return pd.Series(rate + roll_yield(futures, near, far), name="convenience_yield")


NO_SEASON = Season()


def short_factor(
    futures: pd.DataFrame,
    p: SchwartzSmith,
    season: Season = NO_SEASON,
    near: int = 1,
    far: int = 2,
) -> pd.Series:
    """Invert one spread for the Schwartz-Smith short-term factor chi (exact under the model)."""
    s = spread(futures, near, far)
    t1, t2 = s["tau_near"].to_numpy(), s["tau_far"].to_numpy()
    seas: FloatArray | float = 0.0
    if season.amplitude != 0.0:
        if "month_near" not in s.columns:
            raise MisalignedDataError("a seasonal market needs the delivery column")
        seas = season(s["month_far"].to_numpy(float)) - season(s["month_near"].to_numpy(float))
    loading = np.exp(-p.kappa * t2) - np.exp(-p.kappa * t1)
    chi = (s["log_spread"].to_numpy() - (a_tau(p, t2) - a_tau(p, t1)) - seas) / loading
    return pd.Series(chi, index=s.index, name="chi")


@dataclass(frozen=True)
class StorageFit:
    """OLS of log inventory on implied convenience yield."""

    slope: float
    stderr: float
    r2: float
    n: int


def storage_regression(log_inventory: pd.Series, cy: pd.Series) -> StorageFit:
    """Regress log inventory on convenience yield (aligned on dates). Theory of storage: the
    slope is negative (low stocks, high convenience yield)."""
    df = pd.concat([log_inventory.rename("y"), cy.rename("x")], axis=1, join="inner").dropna()
    if len(df) < 3:
        raise MissingValuesError("need at least three overlapping dates")
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    xc, yc = x - x.mean(), y - y.mean()
    sxx = float(xc @ xc)
    if sxx == 0:
        raise InvalidParameterError("convenience yield does not vary")
    slope = float(xc @ yc) / sxx
    resid = yc - slope * xc
    n = len(df)
    stderr = float(np.sqrt(resid @ resid / (n - 2) / sxx))
    r2 = 1.0 - float(resid @ resid) / float(yc @ yc)
    return StorageFit(slope, stderr, r2, n)


def theoretical_storage_slope(p: SchwartzSmith, storage_beta: float, tau_near: float,
                              tau_far: float) -> float:  # fmt: skip
    """Slope of log inventory on convenience yield implied by the simulation's own parameters.

    y = r - (loading chi + const) / dtau, so dy/dchi = -loading / dtau; ln I = -beta chi + ...,
    hence d ln I / dy = -beta dtau / (-loading) = beta dtau / loading (loading < 0).
    """
    loading = np.exp(-p.kappa * tau_far) - np.exp(-p.kappa * tau_near)
    return float(storage_beta * (tau_far - tau_near) / loading)
