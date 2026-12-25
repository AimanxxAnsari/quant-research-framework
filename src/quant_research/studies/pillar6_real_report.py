"""README section and charts for the Pillar 6 real-data study (``qrf study pillar6-report``).

Reads only ``reports/pillar6/development/`` and, once opened, ``reports/pillar6/holdout/`` (and
the cached daily returns for the cumulative chart). Every number and every verdict in the text
is computed from those files. The block goes between the ``PILLAR6-REAL`` README markers when
they exist, and always to ``reports/pillar6/development/README_section.md``.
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
from quant_research.reporting import inject_file, markers, md_table  # noqa: E402
from quant_research.studies.pillar6_real import cache_dir, report_dir  # noqa: E402
from quant_research.studies.pillar6_real_holdout_report import (  # noqa: E402
    block as holdout_block,
)
from quant_research.studies.pillar6_real_stats import ALPHA, DSR_PASS, FAMILIES  # noqa: E402

MARKER = "PILLAR6-REAL"
LABEL = {"curve": "Treasury butterflies", "fx-short": "FX short list", "fx-screen": "FX screen"}
FIG = "reports/pillar6/figures"
COUNTS = ("trials", "never traded", "StepM survivors", "BHY survivors")
RATIOS = ("median Sharpe", "best Sharpe", "SPA p (Holm)", "DSR of best", "PBO")
STOP_FMT = {
    "p (Holm)": "{:.3f}",
    **dict.fromkeys(("max drawdown, no stop", "max drawdown, stop"), "{:.1%}"),
    **dict.fromkeys(("Sharpe, no stop", "Sharpe, stop", "difference"), "{:.2f}"),
}
TESTS_FMT = {**dict.fromkeys(COUNTS, "{:.0f}"), **dict.fromkeys(RATIOS, "{:.2f}")}


def _load(folder: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    trials = pd.read_csv(folder / "trials.csv", index_col="trial")
    return trials, json.loads((folder / "summary.json").read_text())


def _verdict(p: float) -> str:
    return "rejected" if p < ALPHA else "not rejected"


def tests_table(trials: pd.DataFrame, s: dict[str, Any]) -> pd.DataFrame:
    rows = {}
    for f in FAMILIES:
        h12, h3, h4 = s["h1_h2"][f], s["h3"][f], s["h4"][f]
        plain = trials[(trials["family"] == f) & (trials["variant"] == "plain")]
        rows[LABEL[f]] = {
            "trials": h12["trials"],
            "never traded": h12["never traded"],
            "median Sharpe": float(plain["sharpe x1"].median()),
            "best Sharpe": float(plain["sharpe x1"].max()),
            "SPA p (Holm)": h12["spa_p_holm"],
            "StepM survivors": len(h12["stepm_survivors"]),
            "BHY survivors": len(h12["bhy_survivors"]),
            "DSR of best": h3["dsr"] if h3["dsr"] is not None else float("nan"),
            "PBO": h4["pbo"],
        }
    return pd.DataFrame(rows).T


def stop_table(s: dict[str, Any]) -> pd.DataFrame:
    rows = {}
    for f in FAMILIES:
        h = s["h6"][f]
        rows[LABEL[f]] = {"Sharpe, no stop": h["sharpe_plain"], "Sharpe, stop": h["sharpe_stop"],
                          "difference": h["difference"], "p (Holm)": h["p_holm"],
                          "max drawdown, no stop": h["max_drawdown_plain"],
                          "max drawdown, stop": h["max_drawdown_stop"]}  # fmt: skip
    return pd.DataFrame(rows).T


def cost_table(s: dict[str, Any]) -> pd.DataFrame:
    rows = {}
    for f in FAMILIES:
        h = s["h5"][f"{f}|plain"]
        rows[LABEL[f]] = {k.replace("sharpe ", "cost "): v for k, v in h.items()}
    return pd.DataFrame(rows).T


def commentary(trials: pd.DataFrame, s: dict[str, Any]) -> str:
    """Plain sentences computed from the results."""
    lines = []
    rejected = [LABEL[f] for f in FAMILIES if s["h1_h2"][f]["reject_no_skill"]]
    if rejected:
        lines.append(f"After allowing for the search, the SPA test rejects \"no trial beats cash\" "
                     f"for: {', '.join(rejected)}.")  # fmt: skip
    else:
        lines.append("After allowing for the search, no family passes the SPA test: the data "
                     "cannot tell the best trial apart from luck.")  # fmt: skip
    survivors = sum(len(s["h1_h2"][f]["stepm_survivors"]) for f in FAMILIES)
    passes = [LABEL[f] for f in FAMILIES if s["h3"][f]["passes"]]
    lines.append(f"StepM keeps {survivors} of {s['trials']} trials; the best trial's deflated "
                 f"Sharpe ratio reaches {DSR_PASS:.2f} in "
                 f"{', '.join(passes) if passes else 'no family'}.")  # fmt: skip
    pbo = {LABEL[f]: s["h4"][f]["pbo"] for f in FAMILIES}
    worse = [k for k, v in pbo.items() if v > 0.5]
    lines.append("Picking the best rule in sample does worse than a coin flip out of sample "
                 f"(PBO above 0.5) in: {', '.join(worse)}." if worse else
                 "Picking the best rule in sample beats a coin flip out of sample in every "
                 "family (PBO at or below 0.5).")  # fmt: skip
    plain = trials[trials["variant"] == "plain"]
    share = {m: float((plain[f"sharpe x{m}"] > 0).mean()) for m in ("0", "1", "3")}
    lines.append(f"{share['0']:.0%} of trials have a positive Sharpe ratio before costs, "
                 f"{share['1']:.0%} at the registered costs and {share['3']:.0%} at three times "
                 "those costs.")  # fmt: skip
    sig = []
    for f in FAMILIES:
        h = s["h6"][f]
        if h["stop_changes_sharpe"]:
            way = "lowers" if h["difference"] < 0 else "raises"
            sig.append(f"{way} it for {LABEL[f]} ({h['difference']:+.2f}, p = {h['p_holm']:.3f})")
    by = trials.set_index(trials.index.str.rsplit("|", n=1).str[0])
    d = by[by["variant"] == "stop"]["sharpe x1"] - by[by["variant"] == "plain"]["sharpe x1"]
    up, down = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    lines.append(f"The stop-loss raises the Sharpe ratio of {up} trials, lowers it for {down} and "
                 f"leaves {len(d) - up - down} unchanged (the stop never fired). On the family "
                 "averages, after Holm, it "
                 f"{'; '.join(sig) if sig else 'makes no significant difference in any family'}"
                 ".")  # fmt: skip
    curve = plain[plain["family"] == "curve"]
    lines.append(f"Before costs {float((curve['sharpe x0'] > 0).mean()):.0%} of butterfly trials "
                 f"beat cash; at the registered costs {float((curve['sharpe x1'] > 0).mean()):.0%}"
                 " do. The par-bond indices are priced from the same fitted constant-maturity "
                 "yields the signals use, so part of the gross butterfly profit may be "
                 "curve-fitting noise that no one could trade.")  # fmt: skip
    return "\n".join(f"- {x}" for x in lines)


def trials_figure(trials: pd.DataFrame, path: Path) -> None:
    def draw(t: Theme) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(9, 5.6))
        for i, f in enumerate(FAMILIES):
            for k, v in enumerate(("plain", "stop")):
                d = trials[(trials["family"] == f) & (trials["variant"] == v)]["sharpe x1"]
                jitter = np.linspace(-0.12, 0.12, len(d)) if len(d) > 1 else np.zeros(len(d))
                y = i + (0.17 if k == 0 else -0.17) + jitter * 0.5
                ax.plot(d.to_numpy(), y, "o", ms=5, alpha=0.8, color=t.series[k], mec=t.surface,
                        mew=0.6, label=("registered rule" if v == "plain" else "with stop-loss")
                        if i == 0 else None)  # fmt: skip
        ax.axvline(0, color=t.baseline, lw=1.2)
        ax.set_yticks(range(len(FAMILIES)), [LABEL[f] for f in FAMILIES])
        ax.set_ylim(-0.6, len(FAMILIES) - 0.4)
        ax.set_xlabel("annualised Sharpe ratio of excess returns over cash, after costs")
        legend_top(ax, 2, t, loc="upper right")
        share = float((trials.loc[trials["variant"] == "plain", "sharpe x1"] > 0).mean())
        chart_title(ax, f"{share:.0%} of the 73 registered trials earn more than cash after costs",
                    "Every trial and its stop-loss twin, development period", t)  # fmt: skip
        return fig

    save_light_dark(draw, path)


def cumulative_figure(returns: pd.DataFrame, path: Path) -> None:
    curves = {}
    for f in FAMILIES:
        cols = [c for c in returns.columns if c.startswith(f"{f}|") and c.endswith("|plain")]
        avg = returns[cols].fillna(0.0).mean(axis=1)
        avg = avg.loc[returns[cols].notna().any(axis=1).idxmax() :]
        curves[f] = np.exp(np.log1p(avg).cumsum()) - 1.0

    def draw(t: Theme) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(9, 5.2))
        for k, f in enumerate(FAMILIES):
            c = curves[f]
            ax.plot(c.index, c.to_numpy() * 100, color=t.series[k], lw=1.6, label=LABEL[f])
        ax.axhline(0, color=t.baseline, lw=1.0)
        ax.set_ylabel("cumulative excess return over cash, %")
        legend_top(ax, 1, t, loc="upper left")
        ends = {LABEL[f]: float(curves[f].iloc[-1]) for f in FAMILIES}
        best = max(ends, key=lambda k: ends[k])
        chart_title(ax, f"{best} ends the development period {ends[best]:+.1%} over cash",
                    "Equal-weighted average of each family's trials, after costs", t)  # fmt: skip
        return fig

    save_light_dark(draw, path)


def block(settings: Settings) -> str:
    folder = report_dir(settings)
    trials, s = _load(folder)
    fig_dir = settings.root / FIG
    trials_figure(trials, fig_dir / "real_trials.png")
    ret = pd.read_parquet(cache_dir(settings) / "returns_x1.parquet")
    cumulative_figure(ret, fig_dir / "real_cumulative.png")
    last = max(pd.Timestamp(x) for x in trials["end"])
    first = min(pd.Timestamp(x) for x in trials["start"])
    engine = s["engine_check"]
    return f"""### Real data: development period

Pre-registered in [docs/projects/pillar-6/PREREGISTRATION.md](docs/projects/pillar-6/PREREGISTRATION.md)
(tag `pillar6-preregistration`) before any statistic below existed. Trading half-years from
{first:%Y-%m-%d} to {last:%Y-%m-%d}; public FRED data, so the numbers reproduce with your own
free key (`uv run qrf study pillar6-real`). Holdout A (2020 on) is opened separately, once.

{commentary(trials, s)}

**Tests per family** (H1 to H4; SPA p-values Holm-adjusted across the three families):

{md_table(tests_table(trials, s), TESTS_FMT)}

{picture_md(f"{FIG}/real_trials.png", "Sharpe ratio of every trial and its stop-loss twin")}

**Stop-loss against no stop** (H6, Ledoit-Wolf test on each family's average, Holm-adjusted):

{md_table(stop_table(s), STOP_FMT)}

**Share of trials with a positive Sharpe ratio at 0x to 3x the registered costs** (H5):

{md_table(cost_table(s), "{:.0%}")}

{picture_md(f"{FIG}/real_cumulative.png", "Cumulative excess return of each family's average")}

Engine check: {engine["trials"]} trial series re-run on the loop engine; largest relative NAV gap
{engine["max_gap"]:.1e}.
{first_run_note(settings, s)}{holdout_block(settings)}"""  # noqa: E501


FIRST_RUN = "e95a811"  # results of the run whose family matrices were wrong (Deviations)


def first_run_note(settings: Settings, s: dict[str, Any]) -> str:
    """The affected tests from the first development run next to the corrected run."""
    import subprocess

    path = "reports/pillar6/development/summary.json"
    shown = subprocess.run(["git", "show", f"{FIRST_RUN}:{path}"], cwd=settings.root,
                           capture_output=True, text=True, check=False)  # fmt: skip
    if shown.returncode != 0:
        return ""
    first = json.loads(shown.stdout)
    rows = {}
    for f in FAMILIES:
        for label, run in (("first run", first), ("corrected", s)):
            rows[f"{LABEL[f]}, {label}"] = {
                "SPA p (Holm)": run["h1_h2"][f]["spa_p_holm"],
                "StepM survivors": float(len(run["h1_h2"][f]["stepm_survivors"])),
                "PBO": run["h4"][f]["pbo"],
                "stop-loss p (Holm)": run["h6"][f]["p_holm"],
            }
    fmt = {"StepM survivors": "{:.0f}"}
    return f"""
**First development run, kept for the record.** The first run (commit `{FIRST_RUN}`) built each
family's test matrix on the trading days of all three families instead of its own, against the
registered plan; the FX families got about five years of leading zero days and the
curve family a few FX-only days. It was found after
seeing the results and fixed without any other change (see Deviations in the pre-registration).
The affected tests from both runs:

{md_table(pd.DataFrame(rows).T, fmt | dict.fromkeys(("SPA p (Holm)", "PBO", "stop-loss p (Holm)"), "{:.3f}"))}
"""  # noqa: E501


def run(settings: Settings) -> str:
    text = block(settings)
    (report_dir(settings) / "README_section.md").write_text(text)
    readme = settings.root / "README.md"
    if markers(MARKER)[0] in readme.read_text():
        inject_file(readme, MARKER, text)
    return text


STUDY_NAME = "pillar6-report"  # `qrf study pillar6-report` (studies/registry.py)
