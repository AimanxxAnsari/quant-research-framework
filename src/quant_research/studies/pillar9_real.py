"""Pillar 9, step 9.5: the pre-registered real-data VaR and ES study.

    uv run qrf study pillar9-real

It refuses to run until the pre-registration is tagged (``pillar9-preregistration``). Each of
the 18 portfolios runs in its own process (``pillar9_real_run.portfolio_job``); the
cross-sectional exploratory work runs alongside (``pillar9_real_cross``). Tables go to
``reports/pillar9/real/``; the daily forecasts, dated by target day, go to the data folder as
parquet (too large for git, and not logged to the Pillar 12 ledger). The README section is
rebuilt from the saved tables by ``pillar9.compose``.

``execute`` takes the data as an argument, so the whole pipeline also runs on
``pillar9_real_data.simulated_data`` (the slow test does that); only ``run`` reads the
warehouse.
"""

from __future__ import annotations

import json
import logging
import subprocess
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_research.backtest.trial_log import run_manifest
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError, QuantResearchError
from quant_research.studies import pillar9_real_data as d
from quant_research.studies.pillar9_real_cross import cross_job
from quant_research.studies.pillar9_real_run import BENCHMARK, METHODS, RUNS, Task, portfolio_job
from quant_research.validation.multiple_testing import holm

log = logging.getLogger(__name__)

# family -> (table, p-value column)
FAMILIES = {"H1": ("coverage", "cc_p"), "H2": ("coverage", "dq_p"),
            "H3": ("coverage", "z2_p"), "H4": ("fz0", "p_value")}  # fmt: skip


class IncompleteRunError(QuantResearchError):
    """A job failed or a confirmatory family is short; the finished tables were saved."""


def guard(settings: Settings) -> None:
    res = subprocess.run(["git", "-C", str(settings.root), "tag", "-l", d.TAG],
                         capture_output=True, text=True, check=False)  # fmt: skip
    if res.returncode != 0 or not res.stdout.strip():
        raise ConfigError(
            f"the pre-registration is not tagged ({d.TAG}); no real-data run before it"
        )


def report_dir(settings: Settings) -> Path:
    return settings.root / "reports" / "pillar9" / "real"


def forecast_path(settings: Settings, through: str) -> Path:
    return settings.data_dir / "studies" / "pillar9" / f"forecasts_through_{through}.parquet"


def with_holm(results: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Holm-adjusted p-values within each family, on the registered run only."""
    out = dict(results)
    for table, col in FAMILIES.values():
        df = out[table].copy()
        target = f"{col}_holm"
        if target not in df:
            df[target] = float("nan")
        m = (df["run"] == "registered") & (df["method"] != BENCHMARK)
        if table == "coverage":
            m = df["run"] == "registered"
        df.loc[m, target] = holm(df.loc[m, col].to_numpy(dtype=float))
        out[table] = df
    return out


@dataclass(frozen=True)
class JobResult:
    """A finished job: its tables, or the error that stopped it."""

    name: str
    tables: dict[str, pd.DataFrame]
    error: str = ""


def safe_portfolio(task: Task) -> JobResult:
    """``portfolio_job`` that reports a failure instead of losing the other jobs' work."""
    try:
        return JobResult(task.name, portfolio_job(task))
    except Exception:  # noqa: BLE001 - logged with its traceback and reported as a FAIL row
        log.exception("%s failed", task.name)
        return JobResult(task.name, {}, traceback.format_exc())


def safe_cross(data: d.RiskData) -> JobResult:
    try:
        return JobResult("cross-sectional", cross_job(data))
    except Exception:  # noqa: BLE001 - as above
        log.exception("cross-sectional job failed")
        return JobResult("cross-sectional", {}, traceback.format_exc())


def stage(job: JobResult, staging: Path) -> None:
    """Write a finished job's tables at once, so a later crash cannot lose them."""
    folder = staging / job.name.replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in job.tables.items():
        df.to_parquet(folder / f"{name}.parquet", index=False)
    if job.error:
        (folder / "error.txt").write_text(job.error)


def collect(data: d.RiskData, runs: Sequence[str], workers: int,
            staging: Path) -> tuple[dict[str, pd.DataFrame], list[JobResult]]:  # fmt: skip
    """Every job's tables stacked, and the list of jobs that failed."""
    tasks = [Task(name, i, data.returns[name], tuple(runs)) for i, name in enumerate(d.PORTFOLIOS)]
    jobs: list[JobResult] = []
    if workers == 1:  # in-process, for tests
        for t in tasks:
            jobs.append(safe_portfolio(t))
            stage(jobs[-1], staging)
        jobs.append(safe_cross(data))
        stage(jobs[-1], staging)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(safe_cross, data)]
            futures += [pool.submit(safe_portfolio, t) for t in tasks]
            for fut in as_completed(futures):
                jobs.append(fut.result())
                stage(jobs[-1], staging)
    order = {name: i for i, name in enumerate(d.PORTFOLIOS)}
    jobs.sort(key=lambda j: order.get(j.name, len(order)))
    keys = dict.fromkeys(k for j in jobs for k in j.tables)
    stacked = {k: pd.concat([j.tables[k] for j in jobs if k in j.tables], ignore_index=True)
               for k in keys}  # fmt: skip
    return stacked, [j for j in jobs if j.error]


def family_sizes(results: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Finite registered p-values per confirmatory family, and the number expected."""
    out: dict[str, int] = {}
    for fam, (table, col) in FAMILIES.items():
        df = results.get(table)
        if df is None or df.empty:
            out[fam] = 0
            continue
        m = (df["run"] == "registered") & (df["method"] != BENCHMARK if table == "fz0" else True)
        out[fam] = int(np.isfinite(df.loc[m, col].to_numpy(dtype=float)).sum())
    return out


def expected_sizes(n_portfolios: int) -> dict[str, int]:
    n_methods = len(METHODS)
    return {"H1": n_portfolios * n_methods, "H2": n_portfolios * n_methods,
            "H3": n_portfolios * n_methods, "H4": n_portfolios * (n_methods - 1)}  # fmt: skip


def save(results: dict[str, pd.DataFrame], folder: Path, forecasts: Path,
         manifest: dict[str, Any]) -> None:  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    forecasts.parent.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        if name == "forecasts":
            df.to_parquet(forecasts, index=False)
        else:
            df.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")


def load(folder: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))}


def execute(
    data: d.RiskData,
    folder: Path,
    forecasts: Path,
    manifest: dict[str, Any],
    runs: Sequence[str] = tuple(RUNS),
    workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """The whole study on ``data``; writes tables, forecasts and the manifest.

    A job that fails does not stop the others: its traceback goes to the manifest, every
    finished table is saved, no Holm adjustment is made, and ``IncompleteRunError`` is raised
    at the end (a non-zero exit)."""
    staging = forecasts.parent / "staging"
    results, failed = collect(data, runs, workers, staging)
    sizes = {k: int(v.size) for k, v in data.returns.items()}
    found, wanted = family_sizes(results), expected_sizes(len(d.PORTFOLIOS))
    complete = not failed and found == wanted
    if complete:
        results = with_holm(results)
    manifest = {**manifest, "data_through": data.data_through, "returns_per_portfolio": sizes,
                "forecasts_file": forecasts.name, "complete": complete,
                "family_sizes": found,
                "failed_jobs": {j.name: j.error for j in failed}}  # fmt: skip
    save(results, folder, forecasts, manifest)
    if not complete:
        raise IncompleteRunError(
            f"incomplete run: failed jobs {[j.name for j in failed]}, family sizes {found} "
            f"against {wanted}; tables saved without Holm adjustment"
        )
    return results


def run(settings: Settings) -> str:
    guard(settings)
    manifest = run_manifest(settings, {"study": "pillar9-real", "tag": d.TAG})
    data = d.load_real(settings)
    execute(data, report_dir(settings), forecast_path(settings, data.data_through), manifest)
    from quant_research.studies import pillar9, pillar9_real_report

    pillar9_real_report.figures(settings.root, load(report_dir(settings)))
    return pillar9.compose(settings)


STUDY_NAME = "pillar9-real"  # `qrf study pillar9-real` (studies/registry.py)
