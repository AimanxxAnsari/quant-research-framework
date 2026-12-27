"""Pillar 7, step 3: FX carry and the forward-premium regression on the nine currencies.

    uv run qrf study pillar7-fx

Follows docs/projects/pillar-7/PREREGISTRATION.md (tag ``pillar7-preregistration``):

* H1, the headline: HML_FX, long the three highest and short the three lowest interest
  differentials at each month end, through the Pillar 4 weights engine (next fixing fills,
  1 bp a side). Reported alongside: the dollar factor, rank weights, costs at 0x, 2x and 3x,
  before and after 2008.
* H2: the pooled Fama slope with currency fixed effects and Driscoll-Kraay errors, tested
  against 1. Reported alongside: each currency's own slope.

Live FRED data: results carry their "data through" date. p-values saved here are unadjusted;
the Holm adjustment across the five headline tests is in ``pillar7_holm`` (study ``pillar7``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from quant_research.backtest.config import BacktestConfig, load_config
from quant_research.backtest.data import fx_series_ids
from quant_research.backtest.market import Market
from quant_research.data import access, rates
from quant_research.data.settings import Settings
from quant_research.reporting import inject_file
from quant_research.studies.pillar7_common import HISTORY_END, SPLIT, decisions_for, variants
from quant_research.studies.pillar7_report import section
from quant_research.trend.carry import forward_premium, year_fractions
from quant_research.trend.evaluate import nw_lags
from quant_research.trend.fama import fama_regression, next_changes, pooled_fama
from quant_research.trend.strategies import CarryPortfolio, Weighting, known_differentials

log = logging.getLogger(__name__)

CURRENCIES = ("EUR", "GBP", "AUD", "NZD", "JPY", "CHF", "CAD", "NOK", "SEK")
PRICE_FILL_DAYS = 5  # a fixing missing on a day another currency has one
WEIGHTINGS: tuple[Weighting, ...] = ("top_bottom", "dollar", "rank")


def monthly_flags(settings: Settings, days: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """Per currency, True on calendar days whose rate comes from a monthly OECD average."""
    specs = rates.parse_specs(settings.instruments())
    out: dict[str, pd.Series] = {}
    for c in CURRENCIES:
        flags = pd.Series(False, index=days)
        lo = days[0]
        for seg in specs[c].segments:
            hi = pd.Timestamp(seg.until) if seg.until is not None else days[-1]
            flags.loc[lo:hi] = seg.frequency == "monthly"
            lo = hi + pd.Timedelta(days=1)
        out[c] = flags
    return out


def fx_market(settings: Settings, bonds: Sequence[str] = (),
              end: pd.Timestamp = HISTORY_END) -> Market:  # fmt: skip
    """All nine currencies on one calendar, plus any ``bonds`` (par-bond indices, ADR-0017).

    Each currency starts trading on the first date it has both a fixing and a short rate; the
    market ends on the first date any rate stops, or at ``end`` (the end of the pre-registered
    full history unless a forward holdout moves it), whichever is earlier. With bonds the
    calendar is the union of fixing and index dates, and a value missing on a date the others
    have is carried for at most ``PRICE_FILL_DAYS`` days. Without bonds the market is exactly
    the FX market of H1."""
    ids = fx_series_ids(settings)
    spot = access.fx_usd_per_foreign(settings, [ids[c] for c in CURRENCIES])
    spot.columns = list(CURRENCIES)
    short = {c: rates.short_rates(settings, [c])[c] for c in ("USD", *CURRENCIES)}
    last = min(end, *(s.index[-1] for s in short.values()))
    spot = spot.loc[:last].dropna(how="all")
    if bonds:
        px = access.prices(settings, list(bonds)).loc[:last]
        px.index = pd.DatetimeIndex(px.index)
        calendar = pd.DatetimeIndex(spot.index).union(pd.DatetimeIndex(px.dropna(how="all").index))
        spot = pd.concat([spot.reindex(calendar), px.reindex(calendar)], axis=1)
    dates = pd.DatetimeIndex(spot.index)
    for c in CURRENCIES:
        first = max(pd.Timestamp(short[c].dropna().index[0]),
                    pd.Timestamp(spot[c].dropna().index[0]))  # fmt: skip
        filled = spot[c].ffill(limit=PRICE_FILL_DAYS)
        spot[c] = filled.where(dates >= first)
    for b in bonds:
        filled = spot[b].ffill(limit=PRICE_FILL_DAYS)
        spot[b] = filled.where(dates >= pd.Timestamp(spot[b].dropna().index[0]))
    asset_rate = pd.DataFrame(0.0, index=dates, columns=spot.columns)
    for c in CURRENCIES:
        asset_rate[c] = short[c].reindex(dates).where(spot[c].notna()).fillna(0.0)
    cash = short["USD"].reindex(dates)
    return Market(
        open=spot,
        close=spot,
        asset_class={**{c: "fx" for c in CURRENCIES}, **{b: "etf" for b in bonds}},
        asset_rate=asset_rate,
        asset_day_count={
            **{c: rates.day_count(settings, c) for c in CURRENCIES},
            **{b: 360 for b in bonds},
        },  # fmt: skip
        cash_rate=cash,
        cash_day_count=rates.day_count(settings, "USD"),
    )


def carry_results(market: Market, monthly_src: dict[str, pd.Series],
                  config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Headline, alongside and cost rows; and the monthly 1x series by weighting."""
    dec = decisions_for(market)
    return variants(market, lambda w: CarryPortfolio(dec, monthly_src, cast(Weighting, w)),
                    WEIGHTINGS, config)  # fmt: skip


def fama_results(market: Market, monthly_src: dict[str, pd.Series]) -> pd.DataFrame:
    """Pooled slope (headline H2) and each currency's own slope."""
    dec = decisions_for(market)
    diff = known_differentials(market, monthly_src, dec)
    fp = forward_premium(diff, year_fractions(dec))
    levels = market.close.reindex(dec)
    dq = next_changes(pd.DataFrame(np.log(levels.to_numpy()), index=dec, columns=levels.columns))
    ok = fp.notna() & dq.notna()
    fp, dq = fp.where(ok), dq.where(ok)
    periods = int(ok.any(axis=1).sum())
    pooled = pooled_fama(dq, fp, nw_lags(periods))
    rows = {"pooled (fixed effects)": {
        "slope": pooled.slope, "stderr": pooled.stderr, "t_vs_one": pooled.t_vs_one,
        "p_vs_one": pooled.p_vs_one, "t_vs_zero": pooled.t_vs_zero, "n": pooled.n_obs,
        "lags": pooled.lags}}  # fmt: skip
    for c in CURRENCIES:
        n = int(ok[c].sum())
        r = fama_regression(dq[c], fp[c], nw_lags(n))
        rows[c] = {"slope": r.slope, "stderr": r.stderr, "t_vs_one": r.t_vs_one,
                   "p_vs_one": r.p_vs_one, "t_vs_zero": r.t_vs_zero, "n": r.n,
                   "lags": nw_lags(n)}  # fmt: skip
    for label, mask in (("pooled to 2008", fp.index <= SPLIT), ("pooled from 2009",
                                                                 fp.index > SPLIT)):  # fmt: skip
        sub_fp, sub_dq = fp[mask], dq[mask]
        k = int(sub_fp.notna().any(axis=1).sum())
        p = pooled_fama(sub_dq, sub_fp, nw_lags(k))
        rows[label] = {"slope": p.slope, "stderr": p.stderr, "t_vs_one": p.t_vs_one,
                       "p_vs_one": p.p_vs_one, "t_vs_zero": p.t_vs_zero, "n": p.n_obs,
                       "lags": p.lags}  # fmt: skip
    return pd.DataFrame(rows).T


def run(settings: Settings) -> dict[str, object]:
    out: Path = settings.root / "reports" / "pillar7"
    out.mkdir(parents=True, exist_ok=True)
    market = fx_market(settings)
    days = pd.date_range(market.dates[0], market.dates[-1], freq="D")
    monthly_src = monthly_flags(settings, days)
    config = load_config(settings)
    carry, series = carry_results(market, monthly_src, config)
    fama = fama_results(market, monthly_src)
    carry.to_csv(out / "fx_carry.csv", float_format="%.6g")
    fama.to_csv(out / "fama.csv", float_format="%.6g")
    series.to_csv(out / "fx_carry_monthly.csv", float_format="%.8g")
    meta = {"data_through": f"{market.dates[-1]:%Y-%m-%d}",
            "first_date": f"{market.dates[0]:%Y-%m-%d}",
            "config": {"fill": config.fill, "fx_bps": config.costs.bps.get("fx")}}  # fmt: skip
    (out / "fx_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    inject_file(settings.root / "README.md", "PILLAR7-SECTION", section(out))
    log.info("pillar 7 FX results written to %s", out)
    return {"carry": carry, "fama": fama, "meta": meta}


STUDY_NAME = "pillar7-fx"  # `qrf study pillar7-fx` (studies/registry.py)
