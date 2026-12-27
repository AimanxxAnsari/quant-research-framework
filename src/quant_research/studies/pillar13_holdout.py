"""Pillar 13 forward holdout: opened once, not before 2029-12-01 (pre-registration, section 7).

    uv run qrf study pillar13-holdout

Refuses unless the pre-registration is tagged, the frozen holdout file exists, today is on or
after its opening date, and the holdout has never been started. It writes an ``OPENED`` marker
before computing anything, so a crash halfway cannot be retried quietly: the coordinator then
records what happened in the pre-registration's Deviations section. The result is reported
unchanged in a commit the coordinator tags ``pillar13-holdout-opened``.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_research.backtest.trial_log import run_manifest
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.studies import pillar13_real as real
from quant_research.studies import pillar13_real_data as d

OPENED = "OPENED"


def guard(settings: Settings, today: date | None = None) -> Path:
    """Every condition for opening the holdout; returns its folder."""
    d.guard(settings)
    folder = real.holdout_dir(settings)
    frozen = folder / real.FROZEN
    if not frozen.exists():
        raise ConfigError(f"no frozen holdout at {frozen}; run the full history first")
    opens = date.fromisoformat(json.loads(frozen.read_text())["opens_not_before"])
    if opens != d.HOLDOUT_OPENS:
        raise ConfigError(f"frozen opening date {opens} differs from the registered one")
    if (today or datetime.now(UTC).date()) < opens:
        raise ConfigError(f"the Pillar 13 holdout opens on {opens} at the earliest")
    if (folder / OPENED).exists():
        raise ConfigError(f"the holdout was already opened ({folder / OPENED}); it opens once")
    return folder


def same_sign(holdout: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """The registered holdout report: H1 and H2 per series, with the full-history sign."""
    keys = ["series", "test"]
    h = holdout[(holdout["part"] == "all") & holdout["test"].isin(["H1", "H2"])]
    f = full[(full["part"] == "all") & full["test"].isin(["H1", "H2"])]
    out = h[[*keys, "diff", "ci_low", "ci_high", "n_days"]].merge(
        f[[*keys, "diff"]].rename(columns={"diff": "full_history_diff"}), on=keys
    )
    same = (out["diff"] > 0) == (out["full_history_diff"] > 0)
    # no sign to compare when either period's difference could not be computed
    out["same_sign"] = same.where(out["diff"].notna() & out["full_history_diff"].notna())
    return out


def run(settings: Settings) -> str:
    folder = guard(settings)
    (folder / OPENED).write_text(datetime.now(UTC).isoformat(timespec="seconds") + "\n")
    manifest = run_manifest(settings, {"study": "pillar13-holdout", "tag": d.TAG})
    results = real.collect("holdout", manifest["git_commit"])
    full = pd.read_csv(real.report_dir(settings) / "tests.csv")
    results["holdout_report"] = same_sign(results["tests"], full)
    for name, df in results.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return f"holdout results written to {folder}"


STUDY_NAME = "pillar13-holdout"  # `qrf study pillar13-holdout` (studies/registry.py)
