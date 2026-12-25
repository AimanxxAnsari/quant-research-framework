"""Pillar 10, step 10.6: the pre-registered real-data comparison of allocation methods.

    uv run qrf study pillar10-real

Follows docs/projects/pillar-10/PREREGISTRATION.md and refuses to run until it is tagged
(``pillar10-preregistration``). Eight long-only methods on the Pillar 7 market of nine
currencies and seven Treasury par-bond indices, rebalanced at month ends from the last 60
monthly excess returns, through the Pillar 4 weights engine with Pillar 7 costs:

* H1: each method's net Sharpe ratio against 1/N (Ledoit-Wolf 2008), Holm across the 7;
* H2: deflated Sharpe ratio of the best method, counting the 8 trials;
* H3: probability of backtest overfitting by CSCV on the 8 monthly series.

Then the exploratory sensitivities and the descriptive curve, short-rate and factor parts
(``pillar10_real_desc``). The headline tables are written before the slower parts start, the
forward holdout is frozen (``holdout_frozen.json``; opened once by ``qrf study
pillar10-holdout``, not before 2029-01-01) and the README section is composed from the saved
files only (``pillar10.compose``). Live FRED and Treasury data: results carry their "data
through" date.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from quant_research.backtest.config import BacktestConfig, load_config
from quant_research.backtest.market import Market
from quant_research.backtest.trial_log import run_manifest
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.portfolio.allocators import (
    Allocator,
    EqualRiskContribution,
    EqualWeight,
    HierarchicalRiskParity,
    MinimumVariance,
    standard_methods,
)
from quant_research.studies import pillar10_real_data as d
from quant_research.studies import pillar10_real_desc as desc
from quant_research.studies import pillar10_real_run as rr
from quant_research.studies.pillar7_bonds import INDICES
from quant_research.studies.pillar7_fx import CURRENCIES, monthly_flags

log = logging.getLogger(__name__)
UNCONSTRAINED_GROSS = 1000.0  # the engine's leverage guard, lifted for that sensitivity only


def report_dir(settings: Settings) -> Path:
    return settings.root / "reports" / "pillar10" / "real"


def methods() -> dict[str, Allocator]:
    return {m.name: m for m in standard_methods(long_only=True)}


@dataclass(frozen=True)
class Inputs:
    """Everything the study reads, so tests can pass a synthetic world."""

    market: Market
    curve: desc.ParCurve
    short_rate: pd.Series
    flags: dict[str, pd.Series]
    pillar7: pd.DataFrame


def load_inputs(settings: Settings) -> Inputs:
    market = d.allocation_market(settings)
    days = pd.date_range(market.dates[0], market.dates[-1], freq="D")
    return Inputs(market, desc.par_curve(settings), desc.monthly_short_rate(settings),
                  monthly_flags(settings, days), desc.pillar7_monthly(settings.root))  # fmt: skip


# ------------------------------------------------------------------ headline


def headline(inp: Inputs, config: BacktestConfig, folder: Path) -> rr.SetResult:
    """H1 to H3 and the reported-alongside tables, saved as soon as they exist."""
    schedule = d.registered_decisions(inp.market)
    res = rr.run_methods(inp.market, methods(), config, schedule, rr.COST_MULTIPLIERS)
    one = res.monthly[1.0]
    for mult, m in res.monthly.items():
        m.to_csv(folder / f"monthly_x{mult:g}.csv", float_format="%.10g")
    rr.h1_table(one).to_csv(folder / "h1.csv", float_format="%.6g")
    h23 = rr.h2_h3(one)
    (folder / "h2_h3.json").write_text(json.dumps(h23, indent=2) + "\n")
    rr.describe_table(one).to_csv(folder / "describe.csv", float_format="%.6g")
    rr.cost_table(res).to_csv(folder / "costs.csv", float_format="%.6g")
    rr.positions(inp.market, res).to_csv(folder / "positions.csv", float_format="%.6g")
    (folder / "failures.json").write_text(json.dumps(res.failures, indent=2) + "\n")
    return res


# ------------------------------------------------------------------ sensitivities


def _subset(names: tuple[str, ...]) -> dict[str, Allocator]:
    return {k: v for k, v in methods().items() if k in names}


def sensitivity_sets() -> dict[str, dict[str, Any]]:
    """Exploratory variants (pre-registration section 8). The subset universes use half of
    their assets, rounded up, as the minimum (8 is half of 16; 8 of 7 Treasuries could never
    trade). See the dated note in the pre-registration."""
    unc = {m.name: m for m in standard_methods(long_only=False)}
    ewma = {
        "1/N": EqualWeight(),
        "min variance (EWMA)": MinimumVariance("min variance (EWMA)", "ewma"),
        "ERC (EWMA)": EqualRiskContribution("ERC (EWMA)", "ewma"),
        "HRP (EWMA)": HierarchicalRiskParity("HRP (EWMA)", "ewma"),
    }
    return {
        "120-month window": {"methods": methods(), "window": 120},
        "expanding window": {"methods": methods(), "window": None},
        "unconstrained": {"methods": {k: unc[k] for k in ("1/N", "min variance (sample)",
                                                          "shrunk mean-variance")},
                          "gross": UNCONSTRAINED_GROSS},
        "EWMA covariance": {"methods": ewma},
        "Treasuries only": {"methods": methods(), "assets": tuple(INDICES), "min_assets": 4},
        "currencies only": {"methods": methods(), "assets": CURRENCIES, "min_assets": 5},
    }  # fmt: skip


def sensitivities(inp: Inputs, config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exploratory Sharpe table per variant (unadjusted p-values), and the largest gross
    exposure of the unconstrained methods."""
    schedule = d.registered_decisions(inp.market)
    tables, gross = [], {}
    for label, spec in sensitivity_sets().items():
        cfg = replace(config, max_gross_leverage=spec.get("gross", config.max_gross_leverage))
        res = rr.run_methods(inp.market, spec["methods"], cfg, schedule,
                             window=spec.get("window", d.WINDOW),
                             assets=spec.get("assets", d.ASSETS),
                             min_assets=spec.get("min_assets", d.MIN_ASSETS))  # fmt: skip
        t = rr.sharpe_vs_benchmark(res.monthly[1.0])
        t.insert(0, "variant", label)
        t["failures"] = [len(res.failures.get(str(m), [])) for m in t.index]
        tables.append(t)
        if label == "unconstrained":
            for name, strat in res.strategies.items():
                w = strat.decision_weights(inp.market)
                gross[name] = float(w.abs().sum(axis=1).max())
    out = pd.concat(tables)
    out.index.name = "method"
    return out, pd.Series(gross, name="max gross").rename_axis("method").to_frame()


# ------------------------------------------------------------------ descriptive


def descriptive(inp: Inputs, monthly: pd.DataFrame, folder: Path,
                workers: int = 8) -> dict[str, Any]:  # fmt: skip
    """Section 8: curves, short rates, factors and exposures. ``monthly`` holds the eight
    methods' monthly net returns at 1x costs."""
    curve = inp.curve.yields
    fits = desc.svensson_fits(curve, workers)
    desc.rmse_by_year(fits).to_csv(folder / "svensson_rmse_by_year.csv", float_format="%.6g")
    month_end = fits.groupby(pd.DatetimeIndex(fits.index).to_period("M")).last()
    month_end.to_timestamp("M").to_csv(folder / "svensson_month_end.csv", float_format="%.6g")
    desc.curve_pca_table(curve).to_csv(folder / "curve_pca.csv", float_format="%.6g")
    desc.ns_paths(curve).to_csv(folder / "ns_factors_month_end.csv", float_format="%.6g")
    sr_table, sr_meta = desc.short_rate_table(inp.short_rate)
    sr_table.to_csv(folder / "short_rates.csv", float_format="%.6g")
    schedule = d.registered_decisions(inp.market)
    factors = desc.factor_returns(inp.market, curve, inp.flags, schedule)
    factors.to_csv(folder / "factors_monthly.csv", float_format="%.8g")
    series = pd.concat([monthly, inp.pillar7], axis=1, sort=True)
    desc.exposures_table(series, factors).to_csv(folder / "exposures.csv", float_format="%.6g")
    return {"curve_first": f"{curve.index[0]:%Y-%m-%d}",
            "curve_last": f"{curve.index[-1]:%Y-%m-%d}",
            "curve_days": len(curve), "curve_dropped_days": inp.curve.dropped_days,
            "svensson_failed_days": int(fits["rmse"].isna().sum()),
            "short_rate": sr_meta}  # fmt: skip


# ------------------------------------------------------------------ freeze


def freeze(folder: Path, names: list[str], manifest: dict[str, Any]) -> dict[str, Any]:
    """Fix what the forward holdout will run: the same methods, window, eligibility, engine
    settings and costs, on decisions from ``HOLDOUT_START``. Opened by ``pillar10_holdout``."""
    frozen = {"methods": names, "window": d.WINDOW,
              "min_assets": d.MIN_ASSETS,
              "first_decision_on_or_after": f"{d.HOLDOUT_START:%Y-%m-%d}",
              "not_before": f"{d.HOLDOUT_NOT_BEFORE:%Y-%m-%d}", "cost_multiplier": 1.0,
              "test": "none: Sharpe difference against 1/N and whether its sign matches H1",
              "frozen_by_commit": manifest.get("git_commit"),
              "full_history_tag": "pillar10-full-history",
              "opened_tag": "pillar10-holdout-opened"}  # fmt: skip
    (folder / "holdout_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def compute(inp: Inputs, config: BacktestConfig, folder: Path, manifest: dict[str, Any],
            workers: int = 8, reuse_headline: bool = False) -> dict[str, Any]:  # fmt: skip
    """Run the study into ``folder``. With ``reuse_headline`` the headline and sensitivity
    files already in ``folder`` are kept as they are and only the rest is computed (used once,
    after the first run stopped in the descriptive part; see the pre-registration's
    deviations)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    meta: dict[str, Any] = {"data_through": f"{inp.market.dates[-1]:%Y-%m-%d}",
                            "market_first": f"{inp.market.dates[0]:%Y-%m-%d}",
                            "config": {"fill": config.fill, **config.costs.bps},
                            "headline_reused": reuse_headline}  # fmt: skip
    if reuse_headline:
        monthly = pd.read_csv(folder / "monthly_x1.csv", index_col=0, parse_dates=True)
    else:
        monthly = headline(inp, config, folder).monthly[1.0]
        log.info("headline written to %s", folder)
        sens, gross = sensitivities(inp, config)
        sens.to_csv(folder / "sensitivities.csv", float_format="%.6g")
        gross.to_csv(folder / "unconstrained_gross.csv", float_format="%.6g")
    meta["descriptive"] = descriptive(inp, monthly, folder, workers)
    meta["gsw_comparison"] = "skipped: no GSW collector in the warehouse"
    freeze(folder, [str(c) for c in monthly.columns], manifest)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return meta


def _committed(settings: Settings, path: Path) -> bool:
    res = subprocess.run(["git", "-C", str(settings.root), "ls-files", "--error-unmatch",
                          str(path)], capture_output=True, text=True, check=False)  # fmt: skip
    return res.returncode == 0


def run(settings: Settings, compose: Callable[[Settings], str] | None = None) -> str:
    """Run once. If the headline results are already committed they are never recomputed:
    only the parts that did not finish are run (a recorded deviation)."""
    d.guard(settings)
    folder = report_dir(settings)
    if (folder / "holdout_frozen.json").exists():
        raise ConfigError(f"the study already ran ({folder}); a re-run needs a deviation entry")
    reuse = _committed(settings, folder / "h1.csv")
    if reuse:
        log.warning("headline results are committed; computing only the remaining parts")
    manifest = run_manifest(settings, {"study": "pillar10-real", "tag": d.TAG,
                                       "headline_reused": reuse})  # fmt: skip
    compute(load_inputs(settings), load_config(settings), folder, manifest, reuse_headline=reuse)
    from quant_research.studies import pillar10

    return (compose or pillar10.compose)(settings)


STUDY_NAME = "pillar10-real"  # `qrf study pillar10-real` (studies/registry.py)
