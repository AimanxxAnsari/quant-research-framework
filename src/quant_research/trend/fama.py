"""The forward-premium regression (Fama 1984): next period's change in the log USD price of a
currency on this period's forward premium, with Newey-West standard errors.

Uncovered interest parity says the slope is 1; the forward-premium puzzle is a slope below 1,
often below 0. The forward premium here is the interest differential (covered interest
parity), an approximation since 2008 (Du, Tepper and Verdelhan 2018).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError

MIN_OBS = 36


@dataclass(frozen=True)
class FamaResult:
    slope: float
    intercept: float
    stderr: float  # Newey-West
    t_vs_zero: float
    t_vs_one: float
    p_vs_one: float  # two-sided, normal approximation (HAC errors are asymptotic)
    r2: float
    n: int


def next_changes(log_levels: pd.DataFrame) -> pd.DataFrame:
    """Change from each decision to the next, indexed by the earlier decision."""
    return log_levels.diff().shift(-1)


def fama_regression(next_change: pd.Series, premium: pd.Series, hac_lags: int) -> FamaResult:
    """OLS of ``next_change[t]`` on ``premium[t]`` (both indexed by decision t), with
    Newey-West errors up to ``hac_lags`` lags; rows with a missing value are dropped."""
    if hac_lags < 0:
        raise InvalidParameterError(f"hac_lags must be >= 0, got {hac_lags}")
    if not next_change.index.equals(premium.index):
        raise MisalignedDataError("changes and premium must share the decision dates")
    data = pd.concat([next_change.rename("y"), premium.rename("x")], axis=1).dropna()
    if len(data) < MIN_OBS:
        raise MissingValuesError(f"only {len(data)} usable periods (need {MIN_OBS})")
    res = sm.OLS(data["y"], sm.add_constant(data["x"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}
    )
    b, se = float(res.params["x"]), float(res.bse["x"])
    t1 = (b - 1.0) / se
    return FamaResult(b, float(res.params["const"]), se, b / se, t1,
                      float(2 * stats.norm.sf(abs(t1))), float(res.rsquared),
                      int(res.nobs))  # fmt: skip


@dataclass(frozen=True)
class PooledFamaResult:
    slope: float
    stderr: float  # Driscoll-Kraay
    t_vs_zero: float
    t_vs_one: float
    p_vs_one: float  # two-sided, normal approximation
    n_obs: int
    n_periods: int
    lags: int


def pooled_fama(next_change: pd.DataFrame, premium: pd.DataFrame, hac_lags: int,
                fixed_effects: bool = True) -> PooledFamaResult:  # fmt: skip
    """Pooled slope of ``next_change`` on ``premium`` across currencies (columns) and periods
    (rows), with Driscoll-Kraay standard errors.

    With ``fixed_effects`` each currency gets its own intercept (both sides are demeaned
    within currency), so the slope comes from movements over time, as in Fama's per-currency
    regressions. The errors are Newey-West (Bartlett, ``hac_lags`` lags) applied to the
    cross-sectional sums of score contributions x_it e_it per period, which allows for any
    correlation across currencies in the same period (the common dollar shock) and for serial
    correlation (Driscoll and Kraay 1998). Missing cells are dropped; the panel may be
    unbalanced. Asymptotic: no small-sample correction.
    """
    if hac_lags < 0:
        raise InvalidParameterError(f"hac_lags must be >= 0, got {hac_lags}")
    if not next_change.index.equals(premium.index) or list(next_change.columns) != list(
        premium.columns
    ):
        raise MisalignedDataError("changes and premium must have the same dates and currencies")
    ok = next_change.notna() & premium.notna()
    y, x = next_change.where(ok), premium.where(ok)
    if fixed_effects:
        y, x = y - y.mean(), x - x.mean()
    else:
        y, x = y - _grand_mean(y), x - _grand_mean(x)
    n_obs = int(ok.to_numpy().sum())
    if n_obs < MIN_OBS:
        raise MissingValuesError(f"only {n_obs} usable observations (need {MIN_OBS})")
    sxx = float((x**2).sum().sum())
    if sxx <= 0:
        raise InvalidParameterError("the premium does not vary")
    b = float((x * y).sum().sum()) / sxx
    score = (x * (y - b * x)).sum(axis=1, min_count=1).dropna().to_numpy(dtype=float)
    s = _bartlett_long_run(score, hac_lags)
    se = float(np.sqrt(s) / sxx)
    t1 = (b - 1.0) / se
    return PooledFamaResult(b, se, b / se, t1, float(2 * stats.norm.sf(abs(t1))), n_obs,
                            len(score), hac_lags)  # fmt: skip


def _grand_mean(frame: pd.DataFrame) -> float:
    return float(np.nanmean(frame.to_numpy(dtype=float)))


def _bartlett_long_run(h: npt.NDArray[np.float64], lags: int) -> float:
    """Sum of autocovariances of the (mean-zero by construction) scores, Bartlett weights."""
    s = float(h @ h)
    for lag in range(1, min(lags, len(h) - 1) + 1):
        s += 2.0 * (1.0 - lag / (lags + 1.0)) * float(h[lag:] @ h[:-lag])
    return s
