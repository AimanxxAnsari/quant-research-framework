"""Pillar 10, step 10.6: data and the registered constants for the real-data comparison.

Everything here follows docs/projects/pillar-10/PREREGISTRATION.md (tag
``pillar10-preregistration``). The market is the Pillar 7 16-asset market (nine currencies
with carry accrued at their short rates, seven par-bond indices), so returns, fills and costs
are exactly those of Pillar 7 H4b. Monthly excess returns between decisions are simple returns
of the engine's own excess-return index (ADR-0051).
"""

from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd

from quant_research.backtest.market import Market
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.studies.pillar7_bonds import INDICES
from quant_research.studies.pillar7_common import HISTORY_END, decisions_for
from quant_research.studies.pillar7_fx import CURRENCIES, fx_market
from quant_research.trend.calendar import month_ends
from quant_research.trend.strategies import excess_log_index

TAG = "pillar10-preregistration"
WINDOW = 60  # months of returns behind each decision (choice B)
MIN_ASSETS = 8  # fewer eligible assets: hold cash, month excluded (choice E)
SPLIT = pd.Timestamp("2008-12-31")
HOLDOUT_START = pd.Timestamp("2027-01-01")  # choice D
HOLDOUT_NOT_BEFORE = pd.Timestamp("2029-01-01")
# H1 test settings, as registered
SHARPE_BLOCK, SHARPE_REPS, SHARPE_SEED = 6, 5000, 2026
PBO_BLOCKS = 16
# the 30-year yield is not a market yield in this window (Pillar 11 deviation, section 3)
UST30_GAP = (pd.Timestamp("2002-02-19"), pd.Timestamp("2006-02-08"))
UST30 = "UST30Y_TR"
ASSETS = (*CURRENCIES, *INDICES)


def guard(settings: Settings) -> None:
    """Refuse to run before the pre-registration tag exists."""
    res = subprocess.run(["git", "-C", str(settings.root), "tag", "-l", TAG],
                         capture_output=True, text=True, check=False)  # fmt: skip
    if res.returncode != 0 or not res.stdout.strip():
        raise ConfigError(f"the pre-registration is not tagged ({TAG}); no real-data run before it")


def allocation_market(settings: Settings, end: pd.Timestamp = HISTORY_END) -> Market:
    """The Pillar 7 market of all 16 assets, ending where Pillar 7's full history ends (or at
    ``end``, which only the forward holdout moves)."""
    return fx_market(settings, bonds=tuple(INDICES), end=end)


def monthly_excess(market: Market, decisions: pd.DatetimeIndex) -> pd.DataFrame:
    """Simple excess return of each asset from one decision close to the next, row dated at
    the later decision (known at that close). NaN where either end has no value."""
    index = excess_log_index(market).reindex(decisions)
    return pd.DataFrame(np.expm1(index.diff().to_numpy(dtype=float)), index=decisions,
                        columns=index.columns)  # fmt: skip


def ust30_blocked(schedule: pd.DatetimeIndex, window: int | None = WINDOW) -> pd.Series:
    """True at decisions whose lookback or following holding month touches the period when
    the 30-year yield was not a market yield. ``schedule`` is the whole registered decision
    calendar, never a list cut at the data's end: the holding month of the last decision of
    a truncated market still ends at the next scheduled decision, so this answer cannot
    change when later data is removed (the engine's look-ahead check relies on that). An
    expanding window (``window=None``) looks back to the first decision."""
    lo, hi = UST30_GAP
    pos = np.arange(len(schedule))
    back = pos if window is None else np.minimum(pos, window)
    start = schedule[pos - back]
    # past the last scheduled decision, the holding month runs about a month further
    nxt = schedule[1:].append(pd.DatetimeIndex([schedule[-1] + pd.offsets.MonthEnd(1)]))
    return pd.Series((start <= hi) & (nxt >= lo), index=schedule)


def eligibility(market: Market, schedule: pd.DatetimeIndex, returns: pd.DataFrame,
                window: int | None = WINDOW) -> pd.DataFrame:  # fmt: skip
    """True where an asset may be held at each decision in ``returns.index``: a price that day
    and all ``window`` monthly returns behind it (at least ``WINDOW`` for an expanding
    window), and for the UST 30Y no overlap with its blocked period."""
    dec = pd.DatetimeIndex(returns.index)
    priced = market.close.reindex(dec).notna()
    need = WINDOW if window is None else window
    full = returns.notna().astype(float).rolling(need, min_periods=need).sum() == need
    ok = priced & full
    if UST30 in ok.columns:
        blocked = ust30_blocked(schedule, window).reindex(dec).fillna(True).astype(bool)
        ok[UST30] = ok[UST30] & ~blocked
    return ok


def registered_decisions(market: Market) -> pd.DatetimeIndex:
    """Pillar 7 month ends up to the last pre-registered decision (2026-11-30)."""
    return decisions_for(market)


def holdout_schedule(market: Market) -> pd.DatetimeIndex:
    """Every month end of ``market``: the full-history decisions and then the holdout ones.
    Holdout returns are those of decisions on or after ``HOLDOUT_START``."""
    return month_ends(market.dates)
