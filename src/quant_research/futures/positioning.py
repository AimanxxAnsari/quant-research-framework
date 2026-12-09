"""Does managed money follow inventory surprises? The tests in
``docs/projects/pillar-3/PREREGISTRATION.md`` (tagged ``pillar3-preregistration``).

Conventions (from the pre-registration):

* ``net_k = 100 (MM_LONG - MM_SHORT) / OI`` on COT date T_k (a Tuesday), in percentage points.
* Inventory surprise ``s_k``: the stock change in the EIA report for the week ending the Friday
  before T_k (published on T_k + 1 or T_k + 2), minus the average change for the same ISO week
  over the five previous years. Positive: a bigger build than usual.
* Regression for horizon h: ``dnet_{k+h} = a + b s_k + c dnet_k + e``, OLS with Newey-West
  standard errors (4 lags); Holm across all tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.validation.multiple_testing import holm

YEARS = 5
HAC_LAGS = 4
REPORT_LAG_DAYS = 4  # COT Tuesday minus 4 days = the Friday that ends the EIA report week


def net_positioning(long: pd.Series, short: pd.Series, oi: pd.Series) -> pd.Series:
    """Managed money net position in percentage points of open interest."""
    df = pd.concat([long, short, oi], axis=1, join="inner").dropna()
    if df.empty:
        raise MissingValuesError("no dates with long, short and open interest")
    if (df.iloc[:, 2] <= 0).any():
        raise InvalidParameterError("open interest must be positive")
    return pd.Series(100 * (df.iloc[:, 0] - df.iloc[:, 1]) / df.iloc[:, 2], name="net")


def iso_year_week(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """ISO year and ISO week of each date, week 53 folded into week 52. The year must be the ISO
    year: 1 January 2016 is in ISO week 53 of 2015, not a week of 2016."""
    cal = index.isocalendar()
    week = np.minimum(np.asarray(cal.week, dtype=int), 52)
    return np.asarray(cal.year, dtype=int), np.asarray(week, dtype=int)


def _prior_norm(values: pd.Series, years: int) -> pd.Series:
    """For each date, the mean of ``values`` in the same ISO week over the previous ``years``
    calendar years (NaN unless every one of those years has a value)."""
    if years < 1:
        raise InvalidParameterError("years must be at least 1")
    idx = pd.DatetimeIndex(values.index)
    year, week = iso_year_week(idx)
    frame = pd.DataFrame({"v": values.to_numpy(dtype=float), "week": week, "year": year})
    table = frame.pivot_table(index="year", columns="week", values="v", aggfunc="mean")
    table = table.reindex(range(int(table.index.min()), int(table.index.max()) + 1))
    norm = table.rolling(years, min_periods=years).mean().shift(1)
    stacked = norm.stack(future_stack=True)
    keys = pd.MultiIndex.from_arrays([frame["year"], frame["week"]])
    return pd.Series(stacked.reindex(keys).to_numpy(), index=idx)


def seasonal_surprise(stocks: pd.Series, years: int = YEARS) -> pd.Series:
    """Weekly change minus the mean change for the same ISO week over the previous ``years``
    years (NaN until that many prior years exist for the week)."""
    s = stocks.dropna().sort_index()
    change = s.diff()
    return pd.Series(change - _prior_norm(change, years), name="surprise")


def deviation_from_norm(stocks: pd.Series, years: int = YEARS) -> pd.Series:
    """Stock level vs the mean level for the same ISO week over the previous years, in percent
    (context chart only)."""
    s = stocks.dropna().sort_index()
    return pd.Series(100 * (s / _prior_norm(s, years) - 1), name="deviation")


def align(net: pd.Series, surprise: pd.Series) -> pd.DataFrame:
    """One row per COT date T_k with net_k, dnet_k and the surprise for the week ending
    T_k - 4 days. Rows without a matching report are dropped, not filled."""
    n = net.sort_index()
    week_end = pd.DatetimeIndex(n.index) - pd.Timedelta(days=REPORT_LAG_DAYS)
    df = pd.DataFrame({"net": n.to_numpy(), "dnet": n.diff().to_numpy(),
                       "surprise": surprise.reindex(week_end).to_numpy()},
                      index=n.index)  # fmt: skip
    if not df["surprise"].notna().any():
        raise MisalignedDataError("no COT date matches an inventory report week")
    return df


@dataclass(frozen=True)
class LeadLag:
    horizon: int
    b: float
    stderr: float
    t: float
    p: float
    r2: float
    n: int
    sd_surprise: float  # one standard deviation of the surprise, in its own units


def lead_lag(df: pd.DataFrame, horizons: tuple[int, ...] = (1, 2, 3, 4)) -> list[LeadLag]:
    """dnet_{k+h} on s_k and dnet_k, with Newey-West standard errors."""
    out = []
    for h in horizons:
        if h < 1:
            raise InvalidParameterError("horizons must be at least 1 (no look-ahead)")
        y = df["dnet"].shift(-h)
        data = pd.concat([y.rename("y"), df["surprise"], df["dnet"].rename("lag")], axis=1).dropna()
        if len(data) < 30:
            raise MissingValuesError(f"only {len(data)} usable weeks at horizon {h}")
        x = sm.add_constant(data[["surprise", "lag"]])
        res = sm.OLS(data["y"], x).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
        out.append(LeadLag(h, float(res.params["surprise"]), float(res.bse["surprise"]),
                           float(res.tvalues["surprise"]), float(res.pvalues["surprise"]),
                           float(res.rsquared), int(res.nobs),
                           float(data["surprise"].std())))  # fmt: skip
    return out


def holm_adjust(pvalues: list[float]) -> list[float]:
    return [float(p) for p in holm(np.asarray(pvalues, dtype=float))]
