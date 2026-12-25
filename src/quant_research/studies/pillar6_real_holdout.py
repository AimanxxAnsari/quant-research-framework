"""Open Pillar 6 holdout A once and freeze holdout B (PREREGISTRATION.md section 7).

``qrf study pillar6-holdout``:

1. Refuse unless the pre-registration is tagged, the development results are committed and
   unchanged (with the code and config), and holdout A has never been started. A ``STARTED``
   marker is written before any computation, so a run that crashes cannot be quietly repeated.
2. Re-run every trial on the full history. Each trial's Sharpe ratio over the development
   period must match the committed one within CONSISTENCY_TOL: proof that nothing leaks
   backwards. Every per-trial gap is written to ``consistency_gaps.csv``, pass or fail.
3. Per family, the H2 survivors (StepM or BHY), or if there are none the trial with the
   highest development Sharpe ratio, and the equal-weighted average of all the family's trials,
   each next to its stop-loss twin, on holdout A: Sharpe ratio with a 95% interval (Lo 2002),
   and the H6 test repeated on the two family averages.
4. Freeze holdout B: the same selections, opened on or after FORWARD_NOT_BEFORE with data after
   holdout A's last date.

Results go to ``reports/pillar6/holdout/`` and are committed unchanged, tagged
``pillar6-holdout-a-opened``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_research.backtest.trial_log import run_manifest
from quant_research.data.settings import Settings
from quant_research.errors import ConfigError, DataIntegrityError
from quant_research.pairs.sharpe_diff import sharpe_difference
from quant_research.studies import pillar6_real as P
from quant_research.studies import pillar6_real_stats as S
from quant_research.studies.pillar6_real_data import (
    DEV_END,
    FORWARD_NOT_BEFORE,
    HOLDOUT_START,
    SEED,
)

TAG = "pillar6-holdout-a-opened"
FULL_END = "2099-12-31"  # each asset stops at its own last complete day
# 1e-9 until 2026-12-25; loosened after system maths library drift moved some Kalman fits by
# about 2e-8 (PREREGISTRATION.md, Deviations, 2026-12-25)
CONSISTENCY_TOL = 1e-6
FROZEN = "forward_frozen.json"
STARTED = "STARTED"
GAPS = "consistency_gaps.csv"


def guard(settings: Settings) -> None:
    P.guard(settings)
    root, dev = settings.root, P.report_dir(settings)
    if not P._git(root, "ls-files", str(dev / "summary.json")):
        raise ConfigError("development results must be committed before opening holdout A")
    if P._git(root, "status", "--porcelain", "--", str(dev), "src", "config"):
        raise ConfigError("development results, code or config have uncommitted changes")
    refuse_if_started(settings)


def refuse_if_started(settings: Settings) -> None:
    """Holdout A is started once. The marker, the output folder or the tag all count."""
    out = P.report_dir(settings, "holdout")
    if (out / STARTED).exists():
        raise ConfigError(f"holdout A was already started ({out / STARTED}); it runs only once")
    if out.exists() or P._git(settings.root, "tag", "-l", TAG):
        raise ConfigError("holdout A has already been opened; it is opened only once")


def write_started(settings: Settings) -> Path:
    """Mark holdout A as started, before any computation: commit and UTC time."""
    out = P.report_dir(settings, "holdout")
    out.mkdir(parents=True, exist_ok=False)
    marker = out / STARTED
    commit = P._git(settings.root, "rev-parse", "HEAD")
    when = datetime.now(UTC).isoformat(timespec="seconds")
    marker.write_text(f"commit {commit}\nstarted_utc {when}\n")
    return marker


def consistency_gaps(full: pd.DataFrame, committed: pd.DataFrame) -> pd.Series:
    """Per trial: absolute gap between its development Sharpe ratio in the full run and the
    committed one (annualised Sharpe units), largest first."""
    dev = full.loc[: pd.Timestamp(DEV_END)]
    gaps = {t: abs(S.annual_sharpe(dev[t]) - float(committed.loc[t, "sharpe x1"]))
            for t in committed.index}  # fmt: skip
    return pd.Series(gaps, name="sharpe gap").rename_axis("trial").sort_values(ascending=False)


def check_consistency(full: pd.DataFrame, committed: pd.DataFrame) -> float:
    """Largest gap between each trial's development Sharpe in the full run and the committed
    one. Raises if any gap exceeds CONSISTENCY_TOL."""
    return check_gaps(consistency_gaps(full, committed))


def check_gaps(gaps: pd.Series) -> float:
    worst = float(gaps.max())
    if worst > CONSISTENCY_TOL:
        raise DataIntegrityError(
            f"development result changed for {gaps.idxmax()} (gap {worst:.3g})"
        )
    return worst


def selections(summary: dict[str, Any], committed: pd.DataFrame) -> dict[str, list[str]]:
    """Registered picks per family: H2 survivors, else the best development trial (plain ids
    without the variant suffix)."""
    out: dict[str, list[str]] = {}
    for fam in S.FAMILIES:
        h = summary["h1_h2"][fam]
        picked = sorted({*h["stepm_survivors"], *h["bhy_survivors"]})
        if not picked:
            plain = committed[(committed["family"] == fam) & (committed["variant"] == "plain")]
            picked = [str(plain["sharpe x1"].idxmax())]
        out[fam] = [p.rsplit("|", 1)[0] for p in picked]
    return out


def evaluate(full: pd.DataFrame, picks: dict[str, list[str]], start: str,
             end: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Selected trials and family averages, plain and stop, on [start, end]."""
    window = full.loc[pd.Timestamp(start) : pd.Timestamp(end) if end else None]
    out: dict[str, Any] = {"start": str(window.index[0].date()),
                           "end": str(window.index[-1].date())}  # fmt: skip
    for fam in S.FAMILIES:
        rows: dict[str, Any] = {}
        for base in picks[fam]:
            rows[base] = {
                v: S.lo_interval(window[f"{base}|{v}"].dropna()) for v in ("plain", "stop")
            }
        avg = {v: S.family_matrix(window, fam, v).mean(axis=1) for v in ("plain", "stop")}
        rows["family average"] = {v: S.lo_interval(avg[v]) for v in avg}
        both = pd.concat(avg, axis=1).fillna(0.0)
        lw = sharpe_difference(both["stop"].to_numpy(), both["plain"].to_numpy(),
                               block=S.LW_BLOCK, reps=S.REPS, seed=SEED)  # fmt: skip
        rows["h6"] = {"difference": lw.difference * np.sqrt(S.TRADING_DAYS), "p": lw.p_value}
        out[fam] = rows
    return out


def run_holdout(settings: Settings) -> dict[str, Any]:
    guard(settings)
    write_started(settings)
    dev_dir, out = P.report_dir(settings), P.report_dir(settings, "holdout")
    committed = pd.read_csv(dev_dir / "trials.csv", index_col="trial")
    summary = json.loads((dev_dir / "summary.json").read_text())
    manifest = run_manifest(settings, {"stage": "holdout A", "start": HOLDOUT_START})
    col, _, _ = P.collect(FULL_END)
    full = col.frames(1.0)
    gaps = consistency_gaps(full, committed)
    gaps.to_csv(out / GAPS)  # written before the check, so a failure is on record too
    gap = check_gaps(gaps)
    picks = selections(summary, committed)
    holdout_a = evaluate(full, picks, HOLDOUT_START)
    result = {"consistency_max_gap": gap, "consistency_tolerance": CONSISTENCY_TOL,
              "trials_over_1e-9": int((gaps > 1e-9).sum()), "selections": picks,
              "holdout_a": holdout_a}  # fmt: skip
    last = holdout_a["end"]
    frozen = {"selections": picks, "holdout_a_last": last, "not_before": FORWARD_NOT_BEFORE,
              "starts_after": last}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    (out / FROZEN).write_text(json.dumps(frozen, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result


def run(settings: Settings) -> str:
    res = run_holdout(settings)
    return json.dumps({"selections": res["selections"], "end": res["holdout_a"]["end"]})


def frozen_path(settings: Settings) -> Path:
    return P.report_dir(settings, "holdout") / FROZEN


STUDY_NAME = "pillar6-holdout"  # `qrf study pillar6-holdout` (studies/registry.py)
