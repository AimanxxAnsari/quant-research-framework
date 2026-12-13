"""Pillar 11, step 11.4: the pre-registered real-data comparison and vol targeting.

    uv run qrf study pillar11-real

It refuses to run until the pre-registration is tagged (``pillar11-preregistration``): no
real-data statistic exists before that tag. Each of the 16 series runs in its own process
(``pillar11_real_run.series_job``); forecasts are cached in the data folder. Results go to
``reports/pillar11/real/`` and the README Pillar 11 section.
"""

from __future__ import annotations

import json
import logging
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from quant_research.backtest.trial_log import run_manifest
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.studies import pillar11_real_data as d
from quant_research.studies.pillar11_real_run import series_job
from quant_research.validation.multiple_testing import holm

log = logging.getLogger(__name__)
TAG = "pillar11-preregistration"


def guard(settings: Settings) -> None:
    res = subprocess.run(["git", "-C", str(settings.root), "tag", "-l", TAG],
                         capture_output=True, text=True, check=False)  # fmt: skip
    if res.returncode != 0 or not res.stdout.strip():
        raise ConfigError(f"the pre-registration is not tagged ({TAG}); no real-data run before it")


def report_dir(settings: Settings) -> Path:
    return settings.root / "reports" / "pillar11" / "real"


def collect(workers: int = 8) -> dict[str, pd.DataFrame]:
    """Run every series and stack each result table across series."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(series_job, d.SERIES))
    keys = parts[0].keys()
    return {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in keys}


def with_holm(dm: pd.DataFrame) -> pd.DataFrame:
    """Holm-adjusted p-values within each registered family (H2 and H3, per loss)."""
    out = dm.copy()
    out["p_holm"] = float("nan")
    for tag in out["test"].unique():
        if not (tag.startswith("H2") or tag.startswith("H3")):
            continue  # exploratory tests get no family-wise claim
        m = out["test"] == tag
        out.loc[m, "p_holm"] = holm(out.loc[m, "p_value"].to_numpy())
    return out


def vt_holm(tests: pd.DataFrame) -> pd.DataFrame:
    out = tests.copy()
    out["p_holm"] = float("nan")
    m = out["test"] == "H4 sharpe"
    out.loc[m, "p_holm"] = holm(out.loc[m, "p_value"].to_numpy())
    return out


def save(results: dict[str, pd.DataFrame], folder: Path, manifest: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


def load(folder: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))}


def run(settings: Settings) -> str:
    guard(settings)
    manifest = run_manifest(settings, {"study": "pillar11-real", "tag": TAG})
    results = collect()
    for prefix in ("", "sens_"):
        results[f"{prefix}dm"] = with_holm(results[f"{prefix}dm"])
        results[f"{prefix}vt_tests"] = vt_holm(results[f"{prefix}vt_tests"])
    folder = report_dir(settings)
    save(results, folder, manifest)
    from quant_research.studies import pillar11

    return pillar11.compose(settings)


STUDY_NAME = "pillar11-real"  # `qrf study pillar11-real` (studies/registry.py)
