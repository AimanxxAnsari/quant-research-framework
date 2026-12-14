"""Pillar 11 real-data study: registered constants and data loading.

Everything here is fixed by docs/projects/pillar-11/PREREGISTRATION.md (sections 2, 3 and 5,
and the 2026-12-13 deviation on the 30-year index). Loading computes no statistic; the study
driver refuses to run before the pre-registration tag exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant_research.backtest.data import fx_series_ids, load_market
from quant_research.data import access, rates
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError, EmptySeriesError
from quant_research.vol.targeting import treasury_cost

SEED = 2026
MIN_TRAIN = 1000
REFIT_EVERY = 21
HORIZONS = (1, 5, 22)
ROLLING_WINDOW = 2520  # exploratory: ten years
CAP = 4.0
FX_COST = 1e-4  # one way, per unit of notional (ADR-0009)
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 3.0)
MCS_SIZE, MCS_REPS = 0.10, 1000
BOOT_BLOCK, BOOT_REPS = 21, 2000
ALPHA = 0.05

# first day used: the float of each currency (verified against central-bank sources)
FX_START = {
    "EUR": "1999-01-04",
    "GBP": "1973-03-19",
    "AUD": "1983-12-12",
    "NZD": "1985-03-04",
    "JPY": "1973-03-19",
    "CHF": "1973-03-19",
    "CAD": "1973-03-19",
    "NOK": "1992-12-10",
    "SEK": "1992-11-19",
}
MATURITIES = (2, 3, 5, 7, 10, 20, 30)
BOND_LABEL = {m: f"UST{m}Y" for m in MATURITIES}
INDEX_ID = {m: f"UST{m}Y_TR" for m in MATURITIES}
YIELD_ID = {m: f"DGS{m}" for m in MATURITIES}
SERIES: tuple[str, ...] = (*FX_START, *BOND_LABEL.values())
# DGS30 is the 20-year yield plus an extrapolation factor in this window (deviation 2026-12-13)
CONSTRUCTED_30Y = (pd.Timestamp("2002-02-19"), pd.Timestamp("2006-02-08"))


def asset_class(label: str) -> str:
    return "fx" if label in FX_START else "treasury"


def maturity(label: str) -> int:
    for m, lab in BOND_LABEL.items():
        if lab == label:
            return m
    raise ConfigError(f"{label} is not a Treasury series")


def forecast_returns(settings: Settings, label: str) -> pd.Series:
    """Daily log returns of the series as stored, from its registered first day."""
    if label in FX_START:
        sid = fx_series_ids(settings)[label]
        px = access.fx_usd_per_foreign(settings, [sid]).iloc[:, 0]
        px = px.loc[FX_START[label] :]
    else:
        px = access.prices(settings, [INDEX_ID[maturity(label)]]).iloc[:, 0]
    px = px.dropna()
    if len(px) <= MIN_TRAIN:
        raise EmptySeriesError(f"{label}: only {len(px)} prices")
    r = np.log(px).diff().iloc[1:]
    return r.rename(label)


def scoring_mask(
    label: str, origins: pd.DatetimeIndex, horizon: int = HORIZONS[-1]
) -> npt.NDArray[np.bool_]:
    """True where an origin may be scored: for the 30Y, none of its next ``horizon`` trading
    days falls in the constructed window. All True for every other series."""
    keep = np.ones(len(origins), dtype=bool)
    if label != BOND_LABEL[30]:
        return keep
    lo, hi = CONSTRUCTED_30Y
    inside = np.asarray((origins >= lo) & (origins <= hi))
    # origin i is hit if any of rows i+1 .. i+horizon is inside the window
    padded = np.concatenate([inside[1:], np.zeros(horizon, dtype=bool)])
    win = np.lib.stride_tricks.sliding_window_view(padded, horizon)[: len(origins)]
    keep &= ~win.any(axis=1)
    return keep


@dataclass(frozen=True)
class TargetingData:
    """Aligned at each close t: the simple excess return of day t+1 and the cost of trading at t."""

    next_excess: pd.Series
    cost: pd.Series  # one way, per unit of notional, at 1x


def _rate_range(settings: Settings, currencies: list[str]) -> tuple[str, str]:
    """First and last day on which every listed short rate exists."""
    cols = [rates.short_rates(settings, [c]).iloc[:, 0].dropna() for c in currencies]
    first, last = max(c.index[0] for c in cols), min(c.index[-1] for c in cols)
    return f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}"


def targeting_data(settings: Settings, label: str) -> TargetingData:
    """Excess returns over USD cash (FX: plus the foreign short rate), from the later of the
    series start and the first day with every short rate it needs."""
    if label in FX_START:
        first, last = _rate_range(settings, ["USD", label])
        start = max(FX_START[label], first)  # ISO dates compare correctly as text
        m = load_market(settings, fx=[label], start=start, end=last)
    else:
        first, last = _rate_range(settings, ["USD"])
        m = load_market(settings, etfs=[INDEX_ID[maturity(label)]], start=first, end=last)
    cash, assets = m.accrual_factors()
    px = m.close.iloc[:, 0].to_numpy(dtype=float)
    excess = np.full(px.size, np.nan)
    excess[1:] = px[1:] / px[:-1] * assets[1:, 0] - cash[1:]
    dates = m.close.index
    nxt = pd.Series(excess, index=dates).shift(-1).iloc[:-1].rename("next_excess")
    if label in FX_START:
        cost = pd.Series(FX_COST, index=nxt.index)
    else:
        mat = maturity(label)
        y = access.series(settings, [YIELD_ID[mat]]).iloc[:, 0].reindex(nxt.index) / 100.0
        cost = pd.Series(np.nan, index=nxt.index)
        ok = y.notna().to_numpy()
        cost[ok] = treasury_cost(y[ok].to_numpy(), mat)
    return TargetingData(nxt, cost.rename("cost"))
