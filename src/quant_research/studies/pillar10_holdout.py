"""Pillar 10: open the forward holdout, once.

    uv run qrf study pillar10-holdout

Refuses unless the freeze file written by ``pillar10-real`` is committed, today is on or after
its ``not_before`` date (2029-01-01), and the holdout has never been opened (no output folder,
no ``pillar10-holdout-opened`` tag). Runs the frozen methods on every month end of the data,
keeps the months whose decision is on or after 2027-01-01, and reports each method's Sharpe
difference against 1/N and whether its sign matches the full history. No significance test.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from quant_research.backtest.config import load_config
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.studies import pillar10_real_data as d
from quant_research.studies import pillar10_real_run as rr
from quant_research.studies.pillar10_real import methods, report_dir
from quant_research.trend.evaluate import describe

FROZEN = "holdout_frozen.json"
FAR_END = pd.Timestamp("2100-12-31")


def _git(root: Path, *args: str) -> str:
    res = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                         check=False)  # fmt: skip
    return res.stdout.strip() if res.returncode == 0 else ""


def holdout_dir(settings: Settings) -> Path:
    return settings.root / "reports" / "pillar10" / "holdout"


def guard(settings: Settings, today: pd.Timestamp) -> dict[str, Any]:
    """The frozen settings, or a ``ConfigError`` saying why the holdout may not open."""
    frozen_file = report_dir(settings) / FROZEN
    if not _git(settings.root, "ls-files", str(frozen_file)):
        raise ConfigError("the Pillar 10 holdout has not been frozen and committed yet")
    frozen: dict[str, Any] = json.loads(frozen_file.read_text())
    if today < pd.Timestamp(frozen["not_before"]):
        raise ConfigError(f"the Pillar 10 holdout may not be opened before {frozen['not_before']}")
    if holdout_dir(settings).exists() or _git(settings.root, "tag", "-l", frozen["opened_tag"]):
        raise ConfigError("the Pillar 10 holdout has already been opened; it opens only once")
    return frozen


def holdout_table(monthly: pd.DataFrame, h1: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Per method on the holdout months: annualised Sharpe, difference from 1/N and whether
    the sign of that difference matches the full-history H1 difference."""
    m = rr.common(monthly[monthly.index >= start])
    sharpe = m.apply(lambda s: describe(s)["sharpe"])
    out = pd.DataFrame({"sharpe": sharpe, "difference": sharpe - sharpe[rr.BENCHMARK]})
    full = h1["difference"].reindex(out.index)
    out["full_history_difference"] = full
    out["sign_matches"] = (out["difference"] * full > 0).where(full.notna())
    out["months"] = len(m)
    out.index.name = "method"
    return out


def run(settings: Settings, today: pd.Timestamp | None = None) -> str:
    today = today or pd.Timestamp.today().normalize()
    frozen = guard(settings, today)
    market = d.allocation_market(settings, end=FAR_END)
    chosen = {k: v for k, v in methods().items() if k in frozen["methods"]}
    res = rr.run_methods(market, chosen, load_config(settings), d.holdout_schedule(market))
    h1 = pd.read_csv(report_dir(settings) / "h1.csv", index_col=0)
    table = holdout_table(res.monthly[1.0], h1, pd.Timestamp(frozen["first_decision_on_or_after"]))
    out = holdout_dir(settings)
    out.mkdir(parents=True)
    table.to_csv(out / "holdout.csv", float_format="%.6g")
    res.monthly[1.0].to_csv(out / "monthly_x1.csv", float_format="%.10g")
    meta = {
        "data_through": f"{market.dates[-1]:%Y-%m-%d}",
        "opened": f"{pd.Timestamp.today():%Y-%m-%d}",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return table.to_string()


STUDY_NAME = "pillar10-holdout"  # `qrf study pillar10-holdout` (studies/registry.py)
