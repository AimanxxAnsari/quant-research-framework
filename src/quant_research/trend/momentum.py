"""Momentum signals: trailing returns at decisions, EWMA volatility, and volatility-scaled
time-series momentum weights (Moskowitz, Ooi and Pedersen 2012)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_research._typing import sqrt
from quant_research.errors import InvalidParameterError, MisalignedDataError

TRADING_DAYS = 261  # annualisation in Moskowitz, Ooi and Pedersen (2012)
VOL_COM = 60.0  # centre of mass of the EWMA variance, in days
VOL_TARGET = 0.40  # annual volatility each position is scaled to


def trailing_returns(log_index: pd.DataFrame, decisions: pd.DatetimeIndex, months: int,
                     skip: int = 0) -> pd.DataFrame:  # fmt: skip
    """Log return from ``months + skip`` decisions ago to ``skip`` decisions ago, at each
    decision. ``log_index`` is a daily log total-return index; decisions are consecutive month
    ends, so one decision is one month. NaN until enough history."""
    if months < 1 or skip < 0:
        raise InvalidParameterError(f"months must be >= 1 and skip >= 0, got {months}, {skip}")
    missing = decisions.difference(pd.DatetimeIndex(log_index.index))
    if len(missing):
        raise MisalignedDataError(f"decisions not in the index: {list(missing[:3])}")
    levels = log_index.reindex(decisions)
    return levels.shift(skip) - levels.shift(months + skip)


def ewma_vol(returns: pd.DataFrame, com: float = VOL_COM, min_periods: int = 60) -> pd.DataFrame:
    """Annualised volatility from an exponentially weighted variance of daily returns (centre
    of mass ``com`` days), known at the close of each day."""
    if com <= 0:
        raise InvalidParameterError(f"com must be positive, got {com}")
    var = returns.ewm(com=com, min_periods=min_periods).var()
    return sqrt(var * TRADING_DAYS)


def tsmom_weights(trailing: pd.DataFrame, vol: pd.DataFrame,
                  target: float = VOL_TARGET) -> pd.DataFrame:  # fmt: skip
    """Weight sign(trailing return) x target / volatility / N at each decision, with N the
    number of assets that have both a signal and a volatility that day; zero otherwise."""
    if target <= 0:
        raise InvalidParameterError(f"target must be positive, got {target}")
    if not trailing.index.equals(vol.index) or list(trailing.columns) != list(vol.columns):
        raise MisalignedDataError("trailing returns and volatility must be aligned")
    if (vol <= 0).any().any():
        raise InvalidParameterError("volatility must be positive")
    live = trailing.notna() & vol.notna()
    n = live.sum(axis=1).replace(0, np.nan)
    sign = trailing.gt(0).astype(float) - trailing.lt(0).astype(float)
    raw: pd.DataFrame = sign * target / vol
    return raw.where(live).div(n, axis=0).fillna(0.0)
