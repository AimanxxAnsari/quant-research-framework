"""Pillar 7, step 5: cross-sectional currency momentum (H4a) and volatility-scaled trend
across currencies and Treasury indices (H4b).

    uv run qrf study pillar7-momentum

* H4a: the nine currencies ranked on their excess return from decision t-12 to t-1, top three
  long and bottom three short. Alongside: rank weights and the no-skip version (t-12 to t).
* H4b: sign of each asset's 12-month excess return, each position sized to 40% volatility
  over N, across the nine currencies and seven Treasury indices; the whole portfolio scaled
  down when gross leverage would exceed 4. Alongside: currencies only and indices only.

Both run through the Pillar 4 weights engine (next-day fills; 1 bp FX, 2 bp indices). Live FRED
data: results carry their "data through" date. p-values saved here are unadjusted; the
Holm adjustment across the five headline tests is in ``pillar7_holm`` (study ``pillar7``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from quant_research.backtest.config import BacktestConfig, load_config
from quant_research.backtest.market import Market
from quant_research.data.settings import Settings
from quant_research.reporting import inject_file
from quant_research.studies.pillar7_bonds import INDICES
from quant_research.studies.pillar7_common import DecisionStrategy, decisions_for, variants
from quant_research.studies.pillar7_fx import CURRENCIES, fx_market
from quant_research.studies.pillar7_report import section
from quant_research.trend.strategies import MomentumPortfolio, TrendPortfolio

log = logging.getLogger(__name__)


def xs_strategies(dec: pd.DatetimeIndex) -> dict[str, Callable[[], DecisionStrategy]]:
    return {
        "xs_top_bottom": lambda: MomentumPortfolio(dec),
        "xs_rank": lambda: MomentumPortfolio(dec, weighting="rank"),
        "xs_no_skip": lambda: MomentumPortfolio(dec, months=12, skip=0),
    }


def trend_strategies(dec: pd.DatetimeIndex) -> dict[str, Callable[[], DecisionStrategy]]:
    return {
        "trend_all": lambda: TrendPortfolio(dec),
        "trend_fx": lambda: TrendPortfolio(dec, assets=CURRENCIES),
        "trend_bonds": lambda: TrendPortfolio(dec, assets=tuple(INDICES)),
        # exploratory, not pre-registered: the same sizes held long, to see how much of the
        # trend return is the assets' own premium (mostly the Treasury term premium)
        "trend_always_long": lambda: TrendPortfolio(dec, always_long=True),
    }


def run_set(market: Market, makers: dict[str, Callable[[], DecisionStrategy]],
            config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    return variants(market, lambda name: makers[name](), list(makers), config)


def run(settings: Settings) -> dict[str, object]:
    out: Path = settings.root / "reports" / "pillar7"
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(settings)
    fx = fx_market(settings)
    both = fx_market(settings, bonds=tuple(INDICES))
    xs_rows, xs_series = run_set(fx, xs_strategies(decisions_for(fx)), config)
    tr_rows, tr_series = run_set(both, trend_strategies(decisions_for(both)), config)
    rows = pd.concat([xs_rows, tr_rows])
    series = pd.concat([xs_series, tr_series], axis=1)
    rows.to_csv(out / "momentum.csv", float_format="%.6g")
    series.to_csv(out / "momentum_monthly.csv", float_format="%.8g")
    trend = TrendPortfolio(decisions_for(both))
    w = trend.decision_weights(both)
    held = w.abs().sum(axis=1) > 0
    uncapped = trend.uncapped(both).abs().sum(axis=1)[held]
    share = w[held].abs().div(w[held].abs().sum(axis=1), axis=0).mean()
    monthly = tr_series["trend_all"].dropna()
    year = pd.DatetimeIndex(monthly.index).year
    meta = {"data_through": f"{both.dates[-1]:%Y-%m-%d}",
            "trend_capped_decisions": trend.capped_decisions(both),
            "trend_decisions_held": int(held.sum()),
            "trend_uncapped_gross_median": float(uncapped.median()),
            "trend_bond_share_of_gross": float(share[list(INDICES)].sum()),
            "trend_return_to_2009": float(monthly[year < 2010].mean() * 12),
            "trend_return_from_2010": float(monthly[year >= 2010].mean() * 12),
            "config": {"fill": config.fill, "fx_bps": config.costs.bps.get("fx"),
                       "bond_bps": config.costs.bps.get("etf")}}  # fmt: skip
    (out / "momentum_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    inject_file(settings.root / "README.md", "PILLAR7-SECTION", section(out))
    log.info("pillar 7 momentum results written to %s", out)
    return {"momentum": rows, "meta": meta}


STUDY_NAME = "pillar7-momentum"  # `qrf study pillar7-momentum` (studies/registry.py)
