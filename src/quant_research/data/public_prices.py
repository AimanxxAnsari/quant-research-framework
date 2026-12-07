"""Daily price series built from public data (ADR-0017).

No vendor supplies prices any more (ADR-0015), so the price table is built from series already
collected from public sources:

* ``par_bond``: a total-return index for a constant-maturity U.S. Treasury yield (H.15, public
  domain). Each day a par bond is bought at yesterday's yield y (coupon c = y, paid ``freq``
  times a year) and repriced exactly at today's yield after the elapsed time:

      R_t = c * dt + P(y_t; c, M - dt) - 1,    dt = calendar days / 365,

  with P the price per unit face of a bond paying c / freq every 1 / freq years for
  freq * T periods (fractional periods allowed). At y_t = c the bond stays at par and R_t is
  the carry c * dt. Roll-down along the curve is ignored: the yield of the held bond is taken
  to be today's constant-maturity yield.
* ``spot``: a published price used as it is. None is configured: EIA's oil spot prices are
  vendor data (ADR-0020). The kind refuses zero or negative prices (WTI settled below zero on
  20 April 2020).

Each series starts after its last gap longer than ``MAX_GAP_DAYS`` calendar days, a guard
against a series that stops and restarts (none of the configured ones does today). One value per
day is used as both open and close, as for FX fixings; high and low are left missing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from quant_research.errors import EmptySeriesError, InvalidParameterError

MAX_GAP_DAYS = 15
BASE = 100.0
KINDS = ("par_bond", "spot")


def par_price(y: np.ndarray, coupon: np.ndarray, years: np.ndarray, freq: int = 2) -> np.ndarray:
    """Price per unit face of a bond paying ``coupon / freq`` every period for
    ``freq * years`` periods (fractional allowed), at yield ``y`` (decimals, compounded
    ``freq`` times a year). Equals 1 whenever ``y == coupon``."""
    y, coupon, years = (np.asarray(a, dtype=float) for a in (y, coupon, years))
    if freq < 1 or np.any(years <= 0):
        raise InvalidParameterError("need freq >= 1 and positive time to maturity")
    n = freq * years
    v = (1.0 + y / freq) ** -n
    small = np.abs(y) < 1e-12
    annuity = np.where(small, n, (1.0 - v) / np.where(small, 1.0, y / freq))
    return coupon / freq * annuity + v


def par_bond_returns(dates: pd.DatetimeIndex, yields_pct: np.ndarray, maturity: float,
                     freq: int = 2) -> np.ndarray:  # fmt: skip
    """Daily total returns of a constant-maturity par bond from its yields in percent; the
    first day has no return (NaN)."""
    y = np.asarray(yields_pct, dtype=float) / 100.0
    if y.size < 2:
        raise EmptySeriesError("need two or more yields")
    dt = np.diff(dates.values).astype("timedelta64[D]").astype(float) / 365.0
    if np.any(dt <= 0) or np.any(dt >= maturity):
        raise InvalidParameterError("dates must increase, by less than the maturity")
    c = y[:-1]
    ret = c * dt + par_price(y[1:], c, maturity - dt, freq) - 1.0
    return np.concatenate([[np.nan], ret])


def start_after_gaps(dates: pd.DatetimeIndex, max_gap_days: int = MAX_GAP_DAYS) -> int:
    """Index of the first observation after the last gap longer than ``max_gap_days``."""
    gaps = np.flatnonzero(np.diff(dates.values).astype("timedelta64[D]").astype(int)
                          > max_gap_days)  # fmt: skip
    return int(gaps[-1] + 1) if gaps.size else 0


def _one(obs: pd.DataFrame, ticker: str, spec: Mapping[str, Any]) -> pd.DataFrame | None:
    g = obs[obs["series_id"] == spec["series"]].sort_values("date")
    if len(g) < 2:
        return None  # not collected yet: the quality check reports the missing ticker
    g = g.iloc[start_after_gaps(pd.DatetimeIndex(g["date"])) :]
    if spec["kind"] == "par_bond":
        ret = par_bond_returns(pd.DatetimeIndex(g["date"]), g["value"].to_numpy(),
                               float(spec["maturity"]))  # fmt: skip
        price = BASE * np.cumprod(np.concatenate([[1.0], 1.0 + ret[1:]]))
    elif spec["kind"] == "spot":
        price = g["value"].to_numpy(dtype=float)
        if np.any(price <= 0):
            raise InvalidParameterError(f"{ticker}: a spot price is zero or negative")
    else:
        raise InvalidParameterError(f"{ticker}: kind must be one of {KINDS}")
    out = pd.DataFrame({"ticker": ticker, "date": g["date"].to_numpy()})
    for col in ("open", "close", "adj_open", "adj_close"):
        out[col] = price
    for col in ("high", "low", "adj_high", "adj_low", "volume", "adj_volume"):
        out[col] = np.nan
    out["div_cash"], out["split_factor"] = 0.0, 1.0
    lineage = g[["source_id", "retrieved_at", "raw_sha256"]].reset_index(drop=True)
    out["source_id"] = "public:" + lineage["source_id"]
    out["retrieved_at"], out["raw_sha256"] = lineage["retrieved_at"], lineage["raw_sha256"]
    return out


def build_public_prices(obs: pd.DataFrame, specs: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """The price table rows for every configured public series whose source is collected."""
    frames = [f for t, s in specs.items() if (f := _one(obs, t, s)) is not None]
    if not frames:
        return pd.DataFrame(columns=["ticker", "date", "close"])
    return pd.concat(frames, ignore_index=True)
