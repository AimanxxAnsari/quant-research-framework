"""The forward-premium regression (Fama 1984): next period's change in the log USD price of a
currency on this period's forward premium, with Newey-West standard errors.

Uncovered interest parity says the slope is 1; the forward-premium puzzle is a slope below 1,
often below 0. The forward premium here is the interest differential (covered interest
parity), an approximation since 2008 (Du, Tepper and Verdelhan 2018).
"""

from __future__ import annotations

from dataclasses import dataclass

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
