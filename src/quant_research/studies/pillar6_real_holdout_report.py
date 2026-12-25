"""README text and chart for Pillar 6 holdout A, built only from ``reports/pillar6/holdout/``.

Every number and verdict below is computed from the committed holdout files. The H6 p-values
are stored raw per family; the registered Holm adjustment across the three families is applied
here, which changes no stored number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, legend_top, picture_md, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import md_table  # noqa: E402
from quant_research.studies.pillar6_real import report_dir  # noqa: E402
from quant_research.studies.pillar6_real_stats import ALPHA, FAMILIES  # noqa: E402
from quant_research.validation.multiple_testing import holm  # noqa: E402

LABEL = {"curve": "Treasury butterflies", "fx-short": "FX short list", "fx-screen": "FX screen"}
FIG = "reports/pillar6/figures"
VARIANT = {"plain": "no stop", "stop": "stop-loss"}


def load(settings: Settings) -> dict[str, Any] | None:
    """The holdout files, or None if holdout A has not been opened."""
    folder = report_dir(settings, "holdout")
    if not (folder / "summary.json").exists():
        return None
    return {
        "summary": json.loads((folder / "summary.json").read_text()),
        "frozen": json.loads((folder / "forward_frozen.json").read_text()),
        "manifest": json.loads((folder / "manifest.json").read_text()),
        "started": dict(
            line.split(" ", 1) for line in (folder / "STARTED").read_text().split("\n") if line
        ),  # fmt: skip
    }


def _name(tid: str) -> str:
    _, asset, rule = tid.split("|")
    return rule if asset == "screen" else f"{asset} {rule}"


def rows(s: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """(family, row label, {plain, stop}) for each selected trial and each family average."""
    out = []
    for f in FAMILIES:
        fam = s["holdout_a"][f]
        for key in [*s["selections"][f], "family average"]:
            label = "family average" if key == "family average" else _name(key)
            out.append((f, label, fam[key]))
    return out


def sharpe_table(s: dict[str, Any]) -> pd.DataFrame:
    table = {}
    for f, label, r in rows(s):
        line: dict[str, Any] = {}
        for v, name in VARIANT.items():
            x = r[v]
            line[f"Sharpe, {name}"] = f"{x['sharpe']:.2f}"
            line[f"95% interval, {name}"] = f"{x['low']:.2f} to {x['high']:.2f}"
        line["days"] = f"{r['plain']['days']:.0f}"
        table[f"{LABEL[f]}: {label}"] = line
    return pd.DataFrame(table).T


def h6_holm(s: dict[str, Any]) -> dict[str, float]:
    raw = np.array([s["holdout_a"][f]["h6"]["p"] for f in FAMILIES])
    return dict(zip(FAMILIES, holm(raw).tolist(), strict=True))


def h6_table(s: dict[str, Any]) -> pd.DataFrame:
    adj = h6_holm(s)
    table = {}
    for f in FAMILIES:
        h = s["holdout_a"][f]["h6"]
        table[LABEL[f]] = {"difference (stop minus no stop)": f"{h['difference']:+.2f}",
                           "p": f"{h['p']:.3f}", "p (Holm)": f"{adj[f]:.3f}"}  # fmt: skip
    return pd.DataFrame(table).T


def _side(x: dict[str, float]) -> str:
    if x["low"] > 0:
        return "above zero"
    if x["high"] < 0:
        return "below zero"
    return "includes zero"


def commentary(s: dict[str, Any]) -> str:
    """Plain sentences computed from the holdout results."""
    lines = []
    picked = [(f, label, r) for f, label, r in rows(s) if label != "family average"]
    above = [f"{LABEL[f]} ({label})" for f, label, r in picked if _side(r["plain"]) == "above zero"]
    lines.append("The trial picked in each family (the best development trial, as no trial "
                 "survived StepM or BHY) has a 95% interval that lies above zero in "
                 f"{', '.join(above) if above else 'no family'}.")  # fmt: skip
    for f, label, r in picked:
        p = r["plain"]
        lines.append(f"{LABEL[f]}, {label}: Sharpe ratio {p['sharpe']:+.2f} "
                     f"(interval {p['low']:+.2f} to {p['high']:+.2f}, {_side(p)}).")  # fmt: skip
    for f in FAMILIES:
        p = s["holdout_a"][f]["family average"]["plain"]
        lines.append(f"{LABEL[f]}, average of all trials: Sharpe ratio {p['sharpe']:+.2f} "
                     f"(interval {p['low']:+.2f} to {p['high']:+.2f}, {_side(p)}).")  # fmt: skip
    adj = h6_holm(s)
    sig = [f for f in FAMILIES if adj[f] < ALPHA]
    raw_sig = [f for f in FAMILIES if s["holdout_a"][f]["h6"]["p"] < ALPHA and f not in sig]
    text = ("After Holm across the three families, the stop-loss changes the family average's "
            "Sharpe ratio significantly in "
            f"{', '.join(LABEL[f] for f in sig) if sig else 'no family'}.")  # fmt: skip
    if raw_sig:
        text += " Before the adjustment it would be significant for " + ", ".join(
            f"{LABEL[f]} ({s['holdout_a'][f]['h6']['difference']:+.2f}, "
            f"p = {s['holdout_a'][f]['h6']['p']:.3f})" for f in raw_sig) + "."  # fmt: skip
    lines.append(text)
    return "\n".join(f"- {x}" for x in lines)


def figure(s: dict[str, Any], path: Path) -> None:
    data = rows(s)

    def draw(t: Theme) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(9, 5.8))
        n = len(data)
        for k, v in enumerate(VARIANT):
            for i, (_, _, r) in enumerate(data):
                y = n - 1 - i + (0.14 if k == 0 else -0.14)
                x = r[v]
                ax.plot([x["low"], x["high"]], [y, y], color=t.series[k], lw=1.6, alpha=0.8)
                ax.plot(x["sharpe"], y, "o", ms=6, color=t.series[k], mec=t.surface, mew=0.6,
                        label=VARIANT[v] if i == 0 else None)  # fmt: skip
        ax.axvline(0, color=t.baseline, lw=1.2)
        ax.set_yticks(range(n), [f"{LABEL[f]}: {lab}" for f, lab, _ in reversed(data)])
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xlabel(
            "annualised Sharpe ratio of excess returns over cash, after costs, 95% interval"
        )
        legend_top(ax, 2, t, loc="upper left")
        neg = sum(1 for _, _, r in data if r["plain"]["sharpe"] < 0)
        chart_title(ax, f"{neg} of {n} holdout A Sharpe ratios are below zero, without a stop",
                    f"Holdout A, {s['holdout_a']['start']} to {s['holdout_a']['end']}: picked "
                    "trials and family averages", t)  # fmt: skip
        fig.tight_layout()
        return fig

    save_light_dark(draw, path)


def block(settings: Settings) -> str:
    """The holdout A section, or an empty string if it has not been opened."""
    got = load(settings)
    if got is None:
        return ""
    s, fr, st = got["summary"], got["frozen"], got["started"]
    figure(s, settings.root / FIG / "real_holdout.png")
    return f"""
### Real data: holdout A (opened once)

Holdout A runs from {s["holdout_a"]["start"]} to {s["holdout_a"]["end"]} (data through
{got["manifest"]["data_through"]}). It was opened once, on {st["started_utc"][:10]}, from commit
`{st["commit"][:7]}`, with the selections fixed by the development results. A first attempt the
same day stopped in the development re-check before any holdout statistic was computed: a few
Kalman trials differed from the committed development Sharpe ratios by more than the old
tolerance, most likely from a system maths library change. The tolerance was raised to
{s["consistency_tolerance"]:g} in a dated Deviation (pre-registration, 2026-12-25) before this
run. In this run the largest development gap was {s["consistency_max_gap"]:.1e}, and
{s["trials_over_1e-9"]} trials were over 1e-9.

{commentary(s)}

**Picked trials and family averages, without and with the stop-loss** (Lo 2002 intervals):

{md_table(sharpe_table(s))}

{picture_md(f"{FIG}/real_holdout.png", "Holdout A Sharpe ratios with 95% intervals")}

**Stop-loss against no stop on holdout A** (H6, Ledoit-Wolf test on each family's average):

{md_table(h6_table(s))}

Holdout B is frozen with the same selections: it uses data after {fr["starts_after"]} and opens
on or after {fr["not_before"]}.
"""
