"""Turn the raw input values of a resolution into the forecast's target (ADR-0073, ADR-0074).

A target can need more than one observation: a year-on-year change needs two, an h-day return
needs h + 1 prices. The rule names the observation dates (or an origin and a count) and one
transform from this short list; the inputs come in date order, each at its own first release.

| transform | values | outcome |
|---|---|---|
| ``level`` | 1 | x_0 |
| ``difference`` | 2 | x_1 - x_0 |
| ``pct_change`` | 2 | 100 (x_1 / x_0 - 1), percent; x_0 non-zero |
| ``sum_log_returns`` | 2+ | ln x_n - ln x_0, as a sum of daily log returns; positive prices |
| ``sum_sq_log_returns`` | 2+ | sum of (ln x_i - ln x_(i-1))^2; positive prices |
| ``par_bond_sum_log_returns:M`` | 2+ | sum of ln(1 + R_i) for an M-year par bond |
| ``par_bond_sum_sq_log_returns:M`` | 2+ | sum of ln(1 + R_i)^2 for an M-year par bond |

The par-bond transforms take constant-maturity yields in percent and their dates, and compute
the daily par-bond return R_i of ADR-0017 with the same function that builds the published
index (``data.public_prices.par_bond_returns``). Each R_i depends only on two consecutive
yields, so the return of the derived index is settled from raw, unrevised yields with their own
snapshot hashes, never from a rebuilt index level (ADR-0074).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from quant_research.data.public_prices import par_bond_returns
from quant_research.errors import QuantResearchError
from quant_research.forecast.errors import InvalidForecastError

Transform = str
PLAIN: tuple[str, ...] = (
    "level",
    "difference",
    "pct_change",
    "sum_log_returns",
    "sum_sq_log_returns",
)
_PAR = re.compile(r"^par_bond_(sum_log_returns|sum_sq_log_returns):(\d{1,2})$")
PAR_MATURITIES = (2, 3, 5, 7, 10, 20, 30)
TRANSFORMS = PLAIN  # kept for callers that list the plain names


def _par(transform: str) -> tuple[str, int] | None:
    m = _PAR.match(transform)
    if m is None:
        return None
    return m.group(1), int(m.group(2))


def check_transform(transform: str) -> None:
    """Raise ``InvalidForecastError`` unless ``transform`` is a known name."""
    if not isinstance(transform, str):
        raise InvalidForecastError(f"transform must be a string, got {transform!r}")
    par = _par(transform)
    if transform in PLAIN or (par is not None and par[1] in PAR_MATURITIES):
        return
    raise InvalidForecastError(
        f"unknown transform {transform!r}; known: {PLAIN} and "
        f"par_bond_sum_log_returns:M or par_bond_sum_sq_log_returns:M, M in {PAR_MATURITIES}"
    )


def dates_needed(transform: str, n: int) -> bool:
    """Whether ``n`` input values is the right number for ``transform``."""
    if transform == "level":
        return n == 1
    if transform in ("difference", "pct_change"):
        return n == 2
    return n >= 2


def _log_returns(values: Sequence[float]) -> list[float]:
    if any(v <= 0 for v in values):
        raise InvalidForecastError("log returns need positive prices")
    logs = [math.log(v) for v in values]
    return [b - a for a, b in zip(logs, logs[1:], strict=False)]


def _par_log_returns(values: Sequence[float], dates: Sequence[date], maturity: int) -> list[float]:
    if len(dates) != len(values):
        raise InvalidForecastError("par-bond transforms need one date per yield")
    try:
        r = par_bond_returns(pd.DatetimeIndex(list(dates)), np.asarray(values, float), maturity)
    except QuantResearchError as exc:
        raise InvalidForecastError(f"par-bond return failed: {exc}") from exc
    gross = 1.0 + r[1:]
    if np.any(gross <= 0):
        raise InvalidForecastError("par-bond return of -100% or worse")
    return [float(x) for x in np.log(gross)]


def apply_transform(
    transform: str, values: Sequence[float], dates: Sequence[date] | None = None
) -> float:
    """The target value from input values in date order (``dates`` needed for par bonds)."""
    check_transform(transform)
    if not dates_needed(transform, len(values)):
        raise InvalidForecastError(f"{transform} cannot use {len(values)} values")
    if not all(math.isfinite(v) for v in values):
        raise InvalidForecastError("transform inputs must be finite")
    if transform == "level":
        return float(values[0])
    if transform == "difference":
        return float(values[1] - values[0])
    if transform == "pct_change":
        if values[0] == 0:
            raise InvalidForecastError("pct_change from a base of zero is undefined")
        return 100.0 * (values[1] / values[0] - 1.0)
    par = _par(transform)
    if par is not None:
        if dates is None:
            raise InvalidForecastError(f"{transform} needs the observation dates")
        rets = _par_log_returns(values, dates, par[1])
        squared = par[0] == "sum_sq_log_returns"
    else:
        rets = _log_returns(values)
        squared = transform == "sum_sq_log_returns"
    return math.fsum(x * x for x in rets) if squared else math.fsum(rets)
