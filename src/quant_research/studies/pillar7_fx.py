"""Pillar 7, step 3: FX carry and the forward-premium regression on the nine currencies.

    uv run qrf study pillar7-fx

Follows docs/projects/pillar-7/PREREGISTRATION.md (tag ``pillar7-preregistration``):

* H1, the headline: HML_FX, long the three highest and short the three lowest interest
  differentials at each month end, through the Pillar 4 weights engine (next fixing fills,
  1 bp a side). Reported alongside: the dollar factor, rank weights, costs at 0x, 2x and 3x,
  before and after 2008.
* H2: the pooled Fama slope with currency fixed effects and Driscoll-Kraay errors, tested
  against 1. Reported alongside: each currency's own slope.

Live FRED data: results carry their "data through" date. Every p-value here is unadjusted;
the Holm adjustment across the five headline tests is made in the write-up step.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.backtest import weights_engine
from quant_research.backtest.config import BacktestConfig, load_config
from quant_research.backtest.data import fx_series_ids
from quant_research.backtest.market import Market
from quant_research.data import access, rates
from quant_research.data.settings import Settings
from quant_research.reporting import inject_file
from quant_research.studies.pillar7_report import fx_block
from quant_research.trend.calendar import month_ends
from quant_research.trend.carry import forward_premium, year_fractions
from quant_research.trend.evaluate import describe, mean_test, nw_lags, period_excess_returns
from quant_research.trend.fama import fama_regression, next_changes, pooled_fama
from quant_research.trend.strategies import CarryPortfolio, Weighting, known_differentials

log = logging.getLogger(__name__)

CURRENCIES = ("EUR", "GBP", "AUD", "NZD", "JPY", "CHF", "CAD", "NOK", "SEK")
HISTORY_END = pd.Timestamp("2026-12-31")  # the forward holdout starts on 2027-01-01
LAST_DECISION = pd.Timestamp("2026-11-30")
SPLIT = pd.Timestamp("2008-12-31")  # before / after, reported alongside (CIP fails after 2008)
PRICE_FILL_DAYS = 5  # a fixing missing on a day another currency has one
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 3.0)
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


def fx_market(settings: Settings) -> Market:
    """All nine currencies on one calendar. Each currency starts trading on the first date it
    has both a fixing and a short rate; the market ends on the first date any rate stops, or
    at the end of the pre-registered full history, whichever is earlier."""
    ids = fx_series_ids(settings)
    spot = access.fx_usd_per_foreign(settings, [ids[c] for c in CURRENCIES])
    spot.columns = list(CURRENCIES)
    short = {c: rates.short_rates(settings, [c])[c] for c in ("USD", *CURRENCIES)}
    end = min(HISTORY_END, *(s.index[-1] for s in short.values()))
    spot = spot.loc[:end].dropna(how="all")
    dates = pd.DatetimeIndex(spot.index)
    for c in CURRENCIES:
        first = max(pd.Timestamp(short[c].dropna().index[0]),
                    pd.Timestamp(spot[c].dropna().index[0]))  # fmt: skip
        filled = spot[c].ffill(limit=PRICE_FILL_DAYS)
        spot[c] = filled.where(dates >= first)
    asset_rate = pd.DataFrame(
        {c: short[c].reindex(dates).where(spot[c].notna()).fillna(0.0) for c in CURRENCIES}
    )
    cash = short["USD"].reindex(dates)
    return Market(
        open=spot,
        close=spot,
        asset_class={c: "fx" for c in CURRENCIES},
        asset_rate=asset_rate,
        asset_day_count={c: rates.day_count(settings, c) for c in CURRENCIES},
        cash_rate=cash,
        cash_day_count=rates.day_count(settings, "USD"),
    )


def decisions_for(market: Market) -> pd.DatetimeIndex:
    """Month ends of the full calendar, up to the last pre-registered decision."""
    dec = month_ends(market.dates)
    return pd.DatetimeIndex(dec[dec <= LAST_DECISION])


def portfolio_months(market: Market, strategy: CarryPortfolio,
                     config: BacktestConfig) -> pd.Series:  # fmt: skip
    """Monthly net excess returns, only for months the portfolio held positions."""
    result = weights_engine.run(strategy, market, config)
    cash_growth, _ = market.accrual_factors()
    monthly = period_excess_returns(
        result.nav, pd.Series(cash_growth, index=market.dates), strategy.decisions
    )
    held = strategy.decision_weights(market).abs().sum(axis=1) > 0
    return monthly[held.reindex(monthly.index).fillna(False).astype(bool)]


def _summary(monthly: pd.Series) -> dict[str, float]:
    test = mean_test(monthly)
    return {**describe(monthly), "mean_month": test.mean, "t": test.t, "p": test.p,
            "lags": float(test.lags), "first": monthly.index[0].year,
            "last": monthly.index[-1].year}  # fmt: skip


def carry_results(market: Market, monthly_src: dict[str, pd.Series],
                  config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Headline, alongside and cost rows; and the monthly headline series by weighting."""
    dec = decisions_for(market)
    rows: dict[str, dict[str, float]] = {}
    series: dict[str, pd.Series] = {}
    for w in WEIGHTINGS:
        strat = CarryPortfolio(dec, monthly_src, w)
        for mult in COST_MULTIPLIERS:
            checks = config.lookahead_checks if mult == 1.0 else 0
            cfg = replace(config, costs=config.costs.scaled(mult), lookahead_checks=checks)
            m = portfolio_months(market, strat, cfg)
            rows[f"{w} x{mult:g}"] = _summary(m)
            if mult == 1.0:
                series[w] = m
                rows[f"{w} x1 to 2008"] = _summary(m[m.index <= SPLIT])
                rows[f"{w} x1 from 2009"] = _summary(m[m.index > SPLIT])
    return pd.DataFrame(rows).T, pd.DataFrame(series)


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
    inject_file(settings.root / "README.md", "PILLAR7-SECTION", fx_block(out))
    log.info("pillar 7 FX results written to %s", out)
    return {"carry": carry, "fama": fama, "meta": meta}


STUDY_NAME = "pillar7-fx"  # `qrf study pillar7-fx` (studies/registry.py)
