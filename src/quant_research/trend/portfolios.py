"""Cross-sectional portfolios from a signal: terciles, rank weights and equal weights.

Weights are fractions of NAV at each decision date (rows), one column per asset. Assets with
no signal (not yet listed, or no rate) are left out of the ranking and get zero weight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_research.errors import InvalidParameterError

MIN_ASSETS = 3


def _ranked_rows(signal: pd.DataFrame) -> pd.DataFrame:
    if signal.shape[1] < MIN_ASSETS:
        raise InvalidParameterError(f"need at least {MIN_ASSETS} assets, got {signal.shape[1]}")
    return signal


def tercile_weights(signal: pd.DataFrame) -> pd.DataFrame:
    """Long the top third by signal, short the bottom third, equal weights: with n assets
    available on a date, k = n // 3 assets each side at +1/k and -1/k (zero net, gross 2).
    Dates with fewer than 3 available assets are flat. Ties are broken by column order."""
    out = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for date, row in _ranked_rows(signal).iterrows():
        live = row.dropna()
        k = len(live) // 3
        if k == 0:
            continue
        order = live.sort_values(kind="stable")
        out.loc[date, order.index[-k:]] = 1.0 / k
        out.loc[date, order.index[:k]] = -1.0 / k
    return out


def rank_weights(signal: pd.DataFrame) -> pd.DataFrame:
    """Weights proportional to rank minus its average, scaled so longs sum to 1 and shorts
    to -1 (Asness, Moskowitz and Pedersen 2013). Ties share the average rank."""
    ranks = _ranked_rows(signal).rank(axis=1, method="average")
    centred = ranks.sub(ranks.mean(axis=1), axis=0)
    long_sum = centred.clip(lower=0.0).sum(axis=1)
    out = centred.div(long_sum.replace(0.0, np.nan), axis=0)
    return out.fillna(0.0)


def equal_weights(signal: pd.DataFrame) -> pd.DataFrame:
    """1/n long every asset with a signal (the dollar factor for currencies)."""
    live = signal.notna()
    n = live.sum(axis=1).replace(0, np.nan)
    return live.div(n, axis=0).fillna(0.0)


def top_bottom_weights(signal: pd.DataFrame, k: int, min_assets: int) -> pd.DataFrame:
    """Long the ``k`` highest signals at +1/k and short the ``k`` lowest at -1/k (zero net,
    gross 2), on dates with at least ``min_assets`` signals; other dates are flat. This is the
    pre-registered Pillar 7 rule: with 6 to 9 currencies each leg always holds 3, where
    ``tercile_weights`` would hold only 2 with 6 to 8. Ties are broken by column order."""
    if k < 1 or min_assets < 2 * k:
        raise InvalidParameterError(f"need k >= 1 and min_assets >= 2k, got k={k}, {min_assets}")
    out = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for date, row in signal.iterrows():
        live = row.dropna()
        if len(live) < min_assets:
            continue
        order = live.sort_values(kind="stable")
        out.loc[date, order.index[-k:]] = 1.0 / k
        out.loc[date, order.index[:k]] = -1.0 / k
    return out
