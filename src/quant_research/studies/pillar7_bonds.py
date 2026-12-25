"""Pillar 7, step 4: carry and roll-down across the Treasury curve (pre-registration H3).

    uv run qrf study pillar7-bonds

The seven par-bond total-return indices (ADR-0017), ranked at each month end on carry and
roll-down per unit of duration from the constant-maturity curve, duration-neutral, through the
Pillar 4 weights engine (next-day fills, 2 bp a side). Reported alongside: rank weights, costs
at 0x, 2x and 3x, before and after 2008, and how often each maturity is long or short.

Live FRED data: results carry their "data through" date. p-values saved here are unadjusted;
the Holm adjustment across the five headline tests is in ``pillar7_holm`` (study ``pillar7``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import cast

import pandas as pd

from quant_research.backtest.config import BacktestConfig, load_config
from quant_research.backtest.data import load_market
from quant_research.backtest.market import Market
from quant_research.data import access
from quant_research.data.settings import Settings
from quant_research.reporting import inject_file
from quant_research.studies.pillar7_common import HISTORY_END, decisions_for, variants
from quant_research.studies.pillar7_report import section
from quant_research.trend.strategies import BondCarryPortfolio, BondWeighting

log = logging.getLogger(__name__)

INDICES = {"UST2Y_TR": 2.0, "UST3Y_TR": 3.0, "UST5Y_TR": 5.0, "UST7Y_TR": 7.0,
           "UST10Y_TR": 10.0, "UST20Y_TR": 20.0, "UST30Y_TR": 30.0}  # fmt: skip
CURVE = {"DGS3MO": 0.25, "DGS2": 2.0, "DGS3": 3.0, "DGS5": 5.0, "DGS7": 7.0, "DGS10": 10.0,
         "DGS20": 20.0, "DGS30": 30.0}  # fmt: skip
WEIGHTINGS: tuple[BondWeighting, ...] = ("top_bottom", "rank")


def yield_curve(settings: Settings) -> pd.DataFrame:
    """Daily constant-maturity yields in percent, one column per maturity in years."""
    raw = access.series(settings, list(CURVE))
    curve = raw.rename(columns=CURVE)[list(CURVE.values())]
    curve.index = pd.DatetimeIndex(curve.index)
    return curve


def bond_market(settings: Settings) -> Market:
    return load_market(settings, etfs=list(INDICES), end=f"{HISTORY_END:%Y-%m-%d}")


def positions(market: Market, strategy: BondCarryPortfolio) -> pd.DataFrame:
    """For each index, the share of the months it was eligible (while the portfolio held
    positions) in which it was long or short, and the number of those months."""
    w = strategy.decision_weights(market)
    held = w.abs().sum(axis=1) > 0
    eligible = strategy.signals(market)[0][held].notna()
    w = w[held]
    n = eligible.sum()
    return pd.DataFrame({"long": (w > 0).sum() / n, "short": (w < 0).sum() / n,
                         "eligible_months": n})  # fmt: skip


def carry_results(market: Market, curve: pd.DataFrame,
                  config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    dec = decisions_for(market)
    return variants(market,
                    lambda w: BondCarryPortfolio(dec, curve, INDICES, cast(BondWeighting, w)),
                    WEIGHTINGS, config)  # fmt: skip


def run(settings: Settings) -> dict[str, object]:
    out: Path = settings.root / "reports" / "pillar7"
    out.mkdir(parents=True, exist_ok=True)
    market, curve, config = bond_market(settings), yield_curve(settings), load_config(settings)
    rows, series = carry_results(market, curve, config)
    pos = positions(market, BondCarryPortfolio(decisions_for(market), curve, INDICES))
    rows.to_csv(out / "bond_carry.csv", float_format="%.6g")
    series.to_csv(out / "bond_carry_monthly.csv", float_format="%.8g")
    pos.to_csv(out / "bond_positions.csv", float_format="%.6g")
    meta = {"data_through": f"{market.dates[-1]:%Y-%m-%d}",
            "first_date": f"{market.dates[0]:%Y-%m-%d}",
            "config": {"fill": config.fill, "bond_bps": config.costs.bps.get("etf")}}  # fmt: skip
    (out / "bond_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    inject_file(settings.root / "README.md", "PILLAR7-SECTION", section(out))
    log.info("pillar 7 bond results written to %s", out)
    return {"bonds": rows, "positions": pos, "meta": meta}


STUDY_NAME = "pillar7-bonds"  # `qrf study pillar7-bonds` (studies/registry.py)
