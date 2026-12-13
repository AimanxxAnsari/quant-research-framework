"""Monthly returns of a backtest between decision fills, and the pre-registered test of a
mean return (Pillar 7 pre-registration, section 4).

A decision at close t is filled at the next market date, so a month's return runs from one
fill to the next. Excess returns are over USD cash for the same interval, as simple returns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError

MIN_MONTHS = 24
MONTHS_PER_YEAR = 12


def nw_lags(n: int) -> int:
    """Newey-West lag count fixed in the pre-registration: floor(4 (n/100)^(2/9))."""
    if n < 1:
        raise InvalidParameterError(f"need at least one observation, got {n}")
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


@dataclass(frozen=True)
class MeanTest:
    mean: float  # per month
    stderr: float  # Newey-West
    t: float
    p: float  # two-sided, normal approximation
    n: int
    lags: int


def mean_test(returns: pd.Series) -> MeanTest:
    """Mean of a monthly series with a Newey-West t-statistic against zero."""
    x = returns.dropna().to_numpy(dtype=float)
    if len(x) < MIN_MONTHS:
        raise MissingValuesError(f"only {len(x)} months (need {MIN_MONTHS})")
    lags = nw_lags(len(x))
    res = sm.OLS(x, np.ones((len(x), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    mean, se = float(res.params[0]), float(res.bse[0])
    t = mean / se
    return MeanTest(mean, se, t, float(2 * stats.norm.sf(abs(t))), len(x), lags)


def fill_dates(decisions: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> pd.Series:
    """The market date each decision is filled on (the next date), indexed by decision.
    The last decision has no fill yet and is dropped."""
    pos = dates.get_indexer(decisions)
    if (pos < 0).any():
        raise MisalignedDataError("decisions must be market dates")
    keep = pos + 1 < len(dates)
    return pd.Series(dates[pos[keep] + 1], index=decisions[keep])


def period_excess_returns(nav: pd.Series, cash_growth: pd.Series,
                          decisions: pd.DatetimeIndex) -> pd.Series:  # fmt: skip
    """Return of ``nav`` from each decision's fill to the next one's, minus USD cash growth
    over the same interval. Indexed by the earlier decision; a decision is dropped when the
    next decision has not been filled yet (the month is not complete).

    ``cash_growth`` is the growth of USD cash from the previous date to each date (row 0 is
    1), as from ``Market.accrual_factors``.
    """
    if not nav.index.equals(cash_growth.index):
        raise MisalignedDataError("nav and cash growth must share dates")
    fills = fill_dates(decisions, pd.DatetimeIndex(nav.index))
    log_cash = np.log(cash_growth).cumsum()
    start, end = fills.iloc[:-1].to_numpy(), fills.iloc[1:].to_numpy()
    port = nav.reindex(end).to_numpy() / nav.reindex(start).to_numpy() - 1.0
    cash = np.expm1(log_cash.reindex(end).to_numpy() - log_cash.reindex(start).to_numpy())
    return pd.Series(port - cash, index=fills.index[:-1], name="excess")


def describe(monthly: pd.Series) -> dict[str, float]:
    """Annualised mean, volatility and Sharpe ratio, and the worst drawdown of the
    cumulative monthly excess returns (descriptive only; no decision rests on them)."""
    x = monthly.dropna()
    if x.empty:
        raise MissingValuesError("no months to describe")
    sd = float(x.std(ddof=1))
    wealth = (1.0 + x).cumprod()
    drawdown = float((wealth / wealth.cummax() - 1.0).min())
    ann_mean = float(x.mean()) * MONTHS_PER_YEAR
    ann_vol = sd * np.sqrt(MONTHS_PER_YEAR)
    return {
        "mean_ann": ann_mean,
        "vol_ann": ann_vol,
        "sharpe": ann_mean / ann_vol if ann_vol > 0 else float("nan"),
        "max_drawdown": drawdown,
        "months": float(len(x)),
    }
