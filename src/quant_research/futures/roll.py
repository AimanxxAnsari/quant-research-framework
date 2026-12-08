"""Roll schedules and continuous futures series.

Input is a long table of settlement prices: one row per (date, contract) with columns
``date``, ``contract``, ``last_trade`` and ``price`` (the simulated market's ``futures`` table
has this shape).

Roll rule: hold the contract at curve position ``position`` (1 = front) among contracts whose
roll date is still ahead, where a contract's roll date is ``days_before`` business days before
its last trading day. ``held[t]`` is the contract held at the close of day t, after any roll at
that close; it earns the move from t to t + 1.

Series, all on the held contract's prices:

* ``unadjusted``: the held contract's price each day (jumps at every roll).
* ``pnl``: P&L of one contract held, F_{held[t-1]}(t) - F_{held[t-1]}(t-1).
* ``panama``: back-adjusted by adding the roll gaps, so its changes equal ``pnl`` exactly.
* ``ratio``: back-adjusted by multiplying by the roll ratios, so its returns equal the held
  contract's returns exactly.
* ``return_index``: cumulative product of the held contract's daily returns, starting at 1.

Back-adjusted series are anchored to today's contract: the last value equals the unadjusted
price, earlier values change whenever a new roll is added.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.futures.calendar import business_day_before

REQUIRED = ("date", "contract", "last_trade", "price")


@dataclass(frozen=True)
class Continuous:
    """A continuous futures series and the schedule behind it."""

    table: pd.DataFrame  # index date: held, roll, unadjusted, pnl, panama, ratio, return_index
    position: int
    days_before: int


def _check(futures: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in futures.columns]
    if missing:
        raise MisalignedDataError(f"futures table lacks columns {missing}")
    if futures.empty:
        raise MissingValuesError("futures table is empty")
    if (futures["price"] <= 0).any() or futures["price"].isna().any():
        raise InvalidParameterError("prices must be positive and present (ratio adjustment)")


def roll_schedule(futures: pd.DataFrame, position: int = 1, days_before: int = 5) -> pd.Series:
    """The contract held at each close, after any roll at that close."""
    if position < 1 or days_before < 0:
        raise InvalidParameterError("need position >= 1 and days_before >= 0")
    _check(futures)
    first = futures.drop_duplicates("contract")
    lt: dict[str, date] = dict(zip(first["contract"].astype(str), first["last_trade"], strict=True))
    roll_on = {c: business_day_before(d, days_before) for c, d in lt.items()}
    ordered = sorted(roll_on, key=lambda c: (lt[c], c))
    held = {}
    for d in pd.DatetimeIndex(futures["date"].unique()).sort_values():
        alive = [c for c in ordered if roll_on[c] > d.date()]
        if len(alive) < position:
            raise MissingValuesError(f"{d:%Y-%m-%d}: fewer than {position} contracts to hold")
        held[d] = alive[position - 1]
    return pd.Series(held, name="held")


def continuous(futures: pd.DataFrame, position: int = 1, days_before: int = 5) -> Continuous:
    """Build every continuous series for one roll rule."""
    held = roll_schedule(futures, position, days_before)
    px = futures.pivot_table(index="date", columns="contract", values="price", aggfunc="first")
    dates = held.index
    idx = pd.Index(px.columns)
    cur = idx.get_indexer(pd.Index(held.to_numpy()))
    prev = np.concatenate([[cur[0]], cur[:-1]])
    grid = px.reindex(dates).to_numpy()
    rows = np.arange(len(dates))
    unadj = grid[rows, cur]
    prev_today = grid[rows, prev]  # yesterday's contract at today's close
    prev_yday = np.concatenate([[np.nan], grid[rows[:-1], prev[1:]]])
    if np.isnan(unadj).any() or np.isnan(prev_today[1:]).any():
        bad = dates[np.isnan(unadj) | np.isnan(prev_today)][0]
        raise MissingValuesError(f"{bad:%Y-%m-%d}: no price for a held contract")
    pnl = prev_today - prev_yday
    ret = prev_today / prev_yday - 1.0
    rolled = cur != prev
    gap = np.where(rolled, unadj - prev_today, 0.0)  # new minus old at the roll close
    ratio_gap = np.where(rolled, unadj / prev_today, 1.0)
    # back-adjust: every value before a roll moves by the later gaps (anchored to today)
    later_gap = np.concatenate([np.cumsum(gap[::-1])[::-1][1:], [0.0]])
    later_ratio = np.concatenate([np.cumprod(ratio_gap[::-1])[::-1][1:], [1.0]])
    table = pd.DataFrame(
        {
            "held": held.to_numpy(),
            "roll": rolled,
            "unadjusted": unadj,
            "pnl": pnl,
            "panama": unadj + later_gap,
            "ratio": unadj * later_ratio,
            "return_index": np.concatenate([[1.0], np.cumprod(1.0 + ret[1:])]),
        },
        index=dates,
    )
    return Continuous(table, position, days_before)


def reconcile(c: Continuous) -> dict[str, float]:
    """Largest gaps between the stitched series and contract-by-contract accounting.

    ``panama_vs_pnl``: |panama[-1] - panama[0] - sum(pnl)|; ``ratio_vs_index``: largest
    |ratio / ratio[0] - return_index|. Both are zero up to rounding when the roll is right.
    """
    t = c.table
    pnl_sum = float(t["pnl"].iloc[1:].sum())
    panama_gap = abs(float(t["panama"].iloc[-1] - t["panama"].iloc[0]) - pnl_sum)
    ratio_gap = float(np.max(np.abs(t["ratio"] / t["ratio"].iloc[0] - t["return_index"])))
    return {"panama_vs_pnl": panama_gap, "ratio_vs_index": ratio_gap}


def roll_dates(c: Continuous) -> list[date]:
    return [d.date() for d in c.table.index[c.table["roll"].to_numpy()]]
