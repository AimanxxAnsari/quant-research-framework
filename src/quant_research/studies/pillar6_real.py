"""Pillar 6 real-data study, development period (``qrf study pillar6-real``).

Runs the 73 pre-registered trials and their 73 stop-loss twins on every trading half-year that
ends on or before DEV_END, the tests H1 to H6, the section 6 descriptives and the engine check,
and writes ``reports/pillar6/development/``. Daily return series are cached under
``data/studies/pillar6/`` (git-ignored).

It refuses to run until the pre-registration is tagged (``pillar6-preregistration``): no
real-data statistic exists before that tag. Holdout A is opened by a separate step.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_research.backtest.trial_log import run_manifest
from quant_research.data.settings import Settings, load_settings
from quant_research.errors import ConfigError
from quant_research.pairs.halfyear import GRID
from quant_research.studies import pillar6_real_stats as S
from quant_research.studies.pillar6_real_data import (
    BUTTERFLIES,
    CHF_FLOOR,
    COST_MULTIPLIERS,
    DEV_END,
    SCREEN,
    SEED,
    SHORT_LIST,
    half_years,
    load_fly,
    load_pair,
)
from quant_research.studies.pillar6_real_run import (
    VARIANTS,
    Collector,
    fly_window,
    pair_descriptives,
    pair_window,
    screen_select,
)

log = logging.getLogger(__name__)
TAG = "pillar6-preregistration"
ENGINE_SHARE = 0.10
FX_RULES = ("distance", *(f"sscore {h} {o:g}" for h in ("static", "kalman") for o in GRID.s_open),
            *(f"copula {e:g}" for e in GRID.copula_entry))  # fmt: skip
CURVE_RULES = ("distance", *(f"sscore {o:g}" for o in GRID.s_open))


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                          check=False).stdout.strip()  # fmt: skip


def guard(settings: Settings) -> None:
    if not _git(settings.root, "tag", "-l", TAG):
        raise ConfigError(f"the pre-registration is not tagged ({TAG}); no real-data run before it")


def all_trials() -> list[str]:
    """The 73 registered trial ids (plain variant), in a fixed order."""
    fly = [f"curve|{'-'.join(map(str, b))}|{r}" for b in BUTTERFLIES for r in CURVE_RULES]
    short = [f"fx-short|{y}/{x}|{r}" for y, x in SHORT_LIST for r in FX_RULES]
    screen = [f"fx-screen|screen|{r}" for r in FX_RULES]
    return fly + short + screen


def engine_sample() -> set[str]:
    """A seeded 10% of the trials and, separately, 10% of the twins."""
    base = all_trials()
    rng = np.random.default_rng(SEED)
    n = max(1, round(ENGINE_SHARE * len(base)))
    pick = {f"{t}|plain" for t in rng.choice(base, n, replace=False)}
    return pick | {f"{t}|stop" for t in rng.choice(base, n, replace=False)}


def _blocked(y: str, x: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    return CHF_FLOOR if {y, x} == {"EUR", "CHF"} else None


def _fly_job(legs: tuple[int, int, int], end: str, check: set[str]) -> Collector:
    fd = load_fly(load_settings(), legs)
    col = Collector()
    for w in half_years(fd.market.dates, fd.valid, None, end):
        fly_window(fd, w, col, check)
    return col


def _pair_job(y: str, x: str, end: str, check: set[str]) -> tuple[Collector, list[dict]]:
    pdat = load_pair(load_settings(), y, x)
    col, desc = Collector(), []
    for w in half_years(pdat.market.dates, pdat.valid, None, end, _blocked(y, x)):
        pair_window(pdat, w, "fx-short", col, check)
        desc.append(pair_descriptives(pdat, w))
    return col, desc


def _screen_job(labels: list[str], end: str, check: set[str]) -> tuple[Collector, list[dict]]:
    """Screen half-years: select pairs, run the seven rules on each, average equal-weighted."""
    settings = load_settings()
    pairs = {f"{y}/{x}": load_pair(settings, y, x) for y, x in SCREEN}
    windows = {n: {w.label: w for w in half_years(p.market.dates, p.valid, None, end,
                                                  _blocked(p.y, p.x))}
               for n, p in pairs.items()}  # fmt: skip
    col, picks = Collector(), []
    for label in labels:
        chosen = screen_select(pairs, label, windows)
        picks.append({"window": label, "selected": " ".join(chosen), "count": len(chosen)})
        sub = Collector()
        sub_check = {f"fx-screen|{n}|{c.split('|')[2]}|{c.split('|')[3]}"
                     for n in chosen for c in check if c.startswith("fx-screen|")}  # fmt: skip
        for n in chosen:
            pair_window(pairs[n], windows[n][label], "fx-screen", sub, sub_check)
        _merge_screen(col, sub, chosen, pairs, windows, label)
    return col, picks


def _merge_screen(col: Collector, sub: Collector, chosen: list[str], pairs: dict, windows: dict,
                  label: str) -> None:  # fmt: skip
    for rule in FX_RULES:
        for v in VARIANTS:
            tid = f"fx-screen|screen|{rule}|{v}"
            for mult in COST_MULTIPLIERS:
                parts = [sub.returns[mult][f"fx-screen|{n}|{rule}|{v}"][0] for n in chosen]
                if parts:
                    r = pd.concat(parts, axis=1).mean(axis=1)
                else:  # nothing selected: the arm holds cash, an excess return of zero
                    ref = next((n for n in windows if label in windows[n]), None)
                    if ref is None:
                        continue
                    w = windows[ref][label]
                    r = pd.Series(0.0, index=pairs[ref].market.dates[w.first : w.last + 1])
                col.add(tid, mult, r)
            agg = col.activity.setdefault(tid, {})
            for n in chosen:
                for k, val in sub.activity[f"fx-screen|{n}|{rule}|{v}"].items():
                    agg[k] = (
                        min(agg.get(k, 0.0), val) if k == "worst trip" else agg.get(k, 0.0) + val
                    )
            gaps = [g for k, g in sub.gaps.items() if k.endswith(f"|{rule}|{v}")]
            if gaps:
                col.gaps[tid] = max(col.gaps.get(tid, 0.0), *gaps)


def _join(parts: list[Collector]) -> Collector:
    out = Collector()
    for c in parts:
        for mult, d in c.returns.items():
            for tid, series in d.items():
                out.returns.setdefault(mult, {}).setdefault(tid, []).extend(series)
        out.activity.update(c.activity)
        out.gaps.update(c.gaps)
        out.windows.extend(c.windows)
    return out


def _screen_labels(end: str) -> list[str]:
    first = pd.Timestamp("1971-01-01").year
    last = pd.Timestamp(end)
    return [f"{y}H{h}" for y in range(first, last.year + 1) for h in (1, 2)
            if pd.Timestamp(f"{y}-{'06-30' if h == 1 else '12-31'}") <= last]  # fmt: skip


def collect(end: str, workers: int = 0) -> tuple[Collector, pd.DataFrame, pd.DataFrame]:
    """Run every asset. ``workers=1`` runs in this process (used by the tests)."""
    check = engine_sample()
    n = workers or max(1, (os.cpu_count() or 2) - 1)
    labels = _screen_labels(end)
    chunks = [labels[i::n] for i in range(n) if labels[i::n]]
    if n == 1:
        fly_cols = [_fly_job(b, end, check) for b in BUTTERFLIES]
        short_out = [_pair_job(y, x, end, check) for y, x in SHORT_LIST]
        screen_out = [_screen_job(c, end, check) for c in chunks]
    else:
        with ProcessPoolExecutor(max_workers=n) as pool:
            flies = [pool.submit(_fly_job, b, end, check) for b in BUTTERFLIES]
            shorts = [pool.submit(_pair_job, y, x, end, check) for y, x in SHORT_LIST]
            screens = [pool.submit(_screen_job, c, end, check) for c in chunks]
            fly_cols = [f.result() for f in flies]
            short_out = [f.result() for f in shorts]
            screen_out = [f.result() for f in screens]
    col = _join(fly_cols + [c for c, _ in short_out] + [c for c, _ in screen_out])
    desc = pd.DataFrame([row for _, d in short_out for row in d])
    picks = pd.DataFrame([row for _, p in screen_out for row in p]).sort_values("window")
    return col, desc, picks


def report_dir(settings: Settings, stage: str = "development") -> Path:
    return settings.root / "reports" / "pillar6" / stage


def cache_dir(settings: Settings, stage: str = "development") -> Path:
    return settings.data_dir / "studies" / "pillar6" / stage


def analyse(col: Collector, period_end: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trial table and the H1 to H6 summary from everything ``collect`` gathered."""
    by_cost = {m: col.frames(m) for m in COST_MULTIPLIERS}
    missing = sorted({f"{t}|{v}" for t in all_trials() for v in VARIANTS} - set(by_cost[1.0]))
    if missing:
        raise ConfigError(f"registered trials produced no returns: {missing}")
    table = S.trial_table(by_cost, col.activity)
    ret = by_cost[1.0]
    summary: dict[str, Any] = {"period_end": period_end, "trials": len(all_trials()),
                               "twins": len(all_trials())}  # fmt: skip
    summary["h1_h2"] = S.h1_h2(ret, table)
    summary["h3"] = S.h3(ret, table)
    summary["h4"] = S.h4(ret)
    h5 = S.h5(table)
    summary["h5"] = {f"{f}|{v}": h5.loc[(f, v)].to_dict() for f, v in h5.index.tolist()}
    summary["h6"] = S.h6(ret, table)
    gaps = pd.Series(col.gaps, dtype=float)
    summary["engine_check"] = {"trials": len(gaps), "max_gap": float(gaps.max())}
    return table, summary


def run_development(settings: Settings) -> dict[str, Any]:
    guard(settings)
    manifest = run_manifest(settings, {"stage": "development", "period_end": DEV_END})
    col, desc, picks = collect(DEV_END)
    table, summary = analyse(col, DEV_END)
    cache = cache_dir(settings)
    cache.mkdir(parents=True, exist_ok=True)
    for m in COST_MULTIPLIERS:
        col.frames(m).to_parquet(cache / f"returns_x{m:g}.parquet")
    out = report_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "trials.csv")
    desc.to_csv(out / "pair_formation.csv", index=False)
    picks.to_csv(out / "screen_selections.csv", index=False)
    pd.DataFrame(col.windows).to_csv(out / "curve_costs.csv", index=False)
    pd.Series(col.gaps, name="max relative NAV gap").sort_index().to_csv(out / "engine_check.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return summary


def run(settings: Settings) -> str:
    summary = run_development(settings)
    return json.dumps({k: summary[k] for k in ("period_end", "trials", "engine_check")})


STUDY_NAME = "pillar6-real"  # `qrf study pillar6-real` (studies/registry.py)
