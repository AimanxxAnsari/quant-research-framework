"""Pillar 13, step 13.5: the pre-registered real-data study.

    uv run qrf study pillar13-real

Refuses to run until the pre-registration is tagged (``pillar13-preregistration``). Each of
the 16 series runs in its own process (``pillar13_real_run.series_job``). Results go to
``reports/pillar13/real/``, the dated regime forecasts to ``reports/pillar13/real/forecasts/``,
and the frozen forward holdout to ``reports/pillar13/holdout/forward_frozen.json``. Nothing is
written to the Pillar 12 ledger.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from quant_research.backtest.trial_log import run_manifest
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.studies import pillar13_real_data as d
from quant_research.studies.pillar13_real_run import Period, series_job
from quant_research.validation.multiple_testing import holm

FROZEN = "forward_frozen.json"


def report_dir(settings: Settings) -> Path:
    return settings.root / "reports" / "pillar13" / "real"


def holdout_dir(settings: Settings) -> Path:
    return settings.root / "reports" / "pillar13" / "holdout"


def _quiet() -> None:
    # runs once in each worker process only, so the caller's logging is left alone
    logging.getLogger("quant_research").setLevel(logging.ERROR)


def collect(period: Period, commit: str, workers: int = 10) -> dict[str, pd.DataFrame]:
    """Run every series and stack each result table across series. Per-series tables (the
    forecasts) stay separate."""
    jobs = [(label, period, commit) for label in d.SERIES]
    with ProcessPoolExecutor(max_workers=workers, initializer=_quiet) as pool:
        parts = list(pool.map(series_job, jobs))
    out: dict[str, pd.DataFrame] = {}
    for key in parts[0]:
        if not key.startswith("forecasts_"):
            out[key] = pd.concat([p[key] for p in parts], ignore_index=True)
    for p in parts:
        out.update({k: v for k, v in p.items() if k.startswith("forecasts_")})
    return out


def with_holm(tests: pd.DataFrame) -> pd.DataFrame:
    """Holm-adjusted p-values across the one registered family: H1 and H2 on all 16 series."""
    out = tests.copy()
    out["p_holm"] = float("nan")
    fam = out["confirmatory"].astype(bool)
    if int(fam.sum()) != 2 * len(d.SERIES):
        raise ConfigError(f"the Holm family should have {2 * len(d.SERIES)} tests, got {fam.sum()}")
    # a comparison that cannot be computed counts as p = 1 (owner's decision, 2026-12-26)
    p = out.loc[fam, "p_value"].fillna(1.0).to_numpy()
    out.loc[fam, "p_holm"] = holm(p)
    return out


def trials(tests: pd.DataFrame) -> pd.DataFrame:
    """Every comparison run, confirmatory or not, as one trial log (section 5)."""
    cols = ["test", "part", "series", "states", "cost_mult", "rule", "against", "confirmatory",
            "computable", "reason", "diff", "p_value", "p_holm", "n_days"]  # fmt: skip
    t = tests[cols].copy()
    t.insert(0, "trial", t["test"] + "|" + t["part"] + "|" + t["series"])
    return t


def freeze_holdout(settings: Settings, manifest: dict[str, Any], sample: pd.DataFrame) -> Path:
    """Record the forward holdout as registered, once. Re-running the full history later
    (new data) keeps the first freeze, so its dates and commit cannot be moved."""
    folder = holdout_dir(settings)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / FROZEN
    if path.exists():
        return path
    frozen = {
        "registered_in": "docs/projects/pillar-13/PREREGISTRATION.md, section 7",
        "preregistration_tag": d.TAG,
        "frozen_at_commit": manifest["git_commit"],
        "returns_from": f"{d.HOLDOUT_START:%Y-%m-%d}",
        "opens_not_before": d.HOLDOUT_OPENS.isoformat(),
        "opened_in_commit_tagged": d.HOLDOUT_TAG,
        "full_history_last_return": str(pd.to_datetime(sample["last_day"]).max().date()),
        "reports": "per series and test (H1, H2): Sharpe difference, 95% bootstrap interval, "
        "same sign as the full history; no p-value threshold",
    }
    path.write_text(json.dumps(frozen, indent=2) + "\n")
    return path


def save(results: dict[str, pd.DataFrame], folder: Path, manifest: dict[str, Any]) -> None:
    (folder / "forecasts").mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        if name.startswith("forecasts_"):
            df.to_csv(folder / "forecasts" / f"{name.removeprefix('forecasts_')}.csv")
        else:
            df.to_csv(folder / f"{name}.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")


def load(folder: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))}


def run(settings: Settings) -> str:
    d.guard(settings)
    manifest = run_manifest(settings, {"study": "pillar13-real", "tag": d.TAG,
                                       "holdout_start": f"{d.HOLDOUT_START:%Y-%m-%d}"})  # fmt: skip
    if manifest["uncommitted_files"]:
        raise ConfigError("commit the study code before the real-data run: "
                          + ", ".join(manifest["uncommitted_files"]))  # fmt: skip
    results = collect("full", manifest["git_commit"])
    results["tests"] = with_holm(results["tests"])
    results["trials"] = trials(results["tests"])
    folder = report_dir(settings)
    save(results, folder, manifest)
    freeze_holdout(settings, manifest, results["sample"])
    from quant_research.studies import pillar13

    return pillar13.compose(settings)


STUDY_NAME = "pillar13-real"  # `qrf study pillar13-real` (studies/registry.py)
