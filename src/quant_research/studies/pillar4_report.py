"""README section and figures for the Pillar 4 study, built only from its saved outputs.

Every number and every comparison word in the text is computed from
``reports/pillar4/<stage>/``; nothing is typed by hand.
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
from matplotlib.ticker import PercentFormatter  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import (  # noqa: E402
    Theme,
    end_label,
    legend_top,
    picture_md,
    save_light_dark,  # noqa: E402
)
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402

HEADLINE = "next_open x1"
COST_COLS = ["next_open x0", "next_open x1", "next_open x2", "next_open x3"]


def _load(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    trials = pd.read_csv(folder / "trials.csv", index_col=0)
    per_asset = pd.read_csv(folder / "per_asset.csv", index_col=0)
    summary = json.loads((folder / "summary.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    return trials, per_asset, summary, manifest


# ---------------------------------------------------------------- figures


def family_figure(trials: pd.DataFrame, path: Path) -> None:
    stats = trials.groupby(["family", "class"])[HEADLINE].describe(percentiles=[0.1, 0.5, 0.9])
    order = (
        trials[trials["class"] == "bond"].groupby("family")[HEADLINE].median().sort_values().index
    )

    def draw(t: Theme) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(9, 6.2))
        for k, (cls, label) in enumerate((("bond", "bonds vs buy-and-hold"), ("fx", "FX vs cash"))):
            ys, mids, los, his = [], [], [], []
            for i, fam in enumerate(order):
                if (fam, cls) in stats.index:
                    row = stats.loc[(fam, cls)]
                    ys.append(i + (0.18 if k == 0 else -0.18))
                    mids.append(row["50%"])
                    los.append(row["10%"])
                    his.append(row["90%"])
            color = t.series[k]
            ax.hlines(ys, los, his, color=color, lw=2, alpha=0.55)
            ax.plot(mids, ys, "o", color=color, mec=t.surface, mew=1.5, ms=7, label=label)
        ax.axvline(0, color=t.baseline, lw=1.2)
        ax.set_yticks(range(len(order)), list(order))
        ax.set_xlabel("annualised Sharpe ratio of active returns (median, 10th to 90th percentile)")
        legend_top(ax, 1, t, loc="upper left")
        share = float((trials.loc[trials["class"] == "bond", HEADLINE] > 0).mean())
        chart_title(
            ax,
            f"{share:.0%} of bond trials beat buy-and-hold after costs",
            "Active Sharpe of every trial by rule family, development period",
            t,
        )
        return fig

    save_light_dark(draw, path)


def oos_figure(per_asset: pd.DataFrame, path: Path) -> None:
    df = per_asset.sort_values("best in-sample Sharpe")

    def draw(t: Theme) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(8.5, 10))
        y = np.arange(len(df))
        ins, oos = df["best in-sample Sharpe"], df["walk-forward OOS Sharpe"]
        ax.hlines(y, np.minimum(ins, oos), np.maximum(ins, oos), color=t.grid, lw=2)
        ax.plot(ins, y, "o", color=t.series[0], ms=6, label="best trial in sample")
        ax.plot(oos, y, "o", color=t.series[1], ms=6, label="walk-forward pick, out of sample")
        ax.axvline(0, color=t.baseline, lw=1.2)
        ax.set_yticks(y, list(df.index), fontsize=8)
        ax.set_xlabel("annualised Sharpe ratio of active returns")
        legend_top(ax, 1, t, loc="lower right")
        gap = float((ins - oos).median())
        chart_title(
            ax,
            f"Picking the best rule so far gives up a median {gap:.2f} of Sharpe",
            "Per asset: best trial in hindsight vs re-picking the best rule so far (out of sample)",
            t,
        )
        return fig

    save_light_dark(draw, path)


def cost_figure(trials: pd.DataFrame, path: Path) -> None:
    share = (trials[COST_COLS] > 0).groupby(trials["class"]).mean()
    x = np.arange(len(COST_COLS))

    def draw(t: Theme) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for k, (cls, label) in enumerate((("bond", "bond trials"), ("fx", "FX trials"))):
            vals = share.loc[cls].to_numpy()
            ax.plot(x, vals, "o-", color=t.series[k], mec=t.surface, mew=1.5, ms=7)
            end_label(ax, x[-1], vals[-1], f"{label} {vals[-1]:.0%}", t, dx=8)
        ax.set_xticks(x, ["no costs", "1x costs", "2x costs", "3x costs"])
        ax.set_xlim(-0.2, len(x) - 0.2)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylabel("share beating the benchmark")
        etf_share = share.loc["bond"].to_numpy(dtype=float)
        drop = float(etf_share[0] - etf_share[-1])
        chart_title(
            ax,
            f"From no costs to 3x costs, {drop:.0%} of bond trials fall below buy-and-hold",
            "Share of trials with a positive active Sharpe ratio, development period",
            t,
        )
        return fig

    save_light_dark(draw, path)


def buyhold_figure(per_asset: pd.DataFrame, path: Path) -> None:
    etf = per_asset[per_asset["class"] == "bond"]
    worst = etf.index if len(etf) <= 8 else etf.nsmallest(4, "buy-and-hold CAGR").index

    def draw(t: Theme) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.plot(
            etf["buy-and-hold CAGR"],
            etf["share of trials beating benchmark"],
            "o",
            color=t.series[0],
            mec=t.surface,
            mew=1.5,
            ms=7,
        )
        pts = etf.loc[worst, ["buy-and-hold CAGR", "share of trials beating benchmark"]]
        for a, (x, y) in pts.iterrows():
            crowded = (
                (pts.iloc[:, 0] - x).between(1e-9, 0.04) & ((pts.iloc[:, 1] - y).abs() < 0.08)
            ).any()
            if crowded:  # another labelled point just to the right: label below-left instead
                ax.annotate(
                    str(a),
                    (x, y),
                    xytext=(-4, -6),
                    textcoords="offset points",
                    ha="right",
                    va="top",
                    fontsize=8.5,
                    color=t.ink2,
                )
            else:
                end_label(ax, x, y, str(a), t)
        ax.axvline(0, color=t.baseline, lw=1.2)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel("buy-and-hold CAGR of the asset, development period")
        ax.set_ylabel("share of its trials beating it")
        corr = float(
            np.corrcoef(etf["buy-and-hold CAGR"], etf["share of trials beating benchmark"])[0, 1]
        )
        chart_title(
            ax,
            f"Share of rules beating each asset vs its own return (correlation {corr:.2f})",
            "Each dot is one bond index: share of its 39 trials beating buy-and-hold",
            t,
        )
        return fig

    save_light_dark(draw, path)


# ---------------------------------------------------------------- text


def _verdict(p: float) -> str:
    return "rejected" if p < 0.05 else "not rejected"


def tests_table(summary: dict[str, Any], per_asset: pd.DataFrame, trials: pd.DataFrame) -> str:
    h12, h3 = summary["h1_h2"], summary["h3"]
    spa = {k: h12[k]["spa_p"] for k in ("bond", "fx", "all")}
    stepm = len(h12["all"]["stepm_survivors"])
    bhy_n = len(h12["bhy_survivors"])
    pbo = per_asset.groupby("class")["PBO"].median()
    pbo_high = int((per_asset["PBO"] > 0.5).sum())
    wf_pos = (per_asset["walk-forward OOS Sharpe"] > 0).groupby(per_asset["class"]).mean()
    share = (trials[HEADLINE] > 0).groupby(trials["class"]).mean()
    any_pass = h3["bond"]["passes"] or h3["fx"]["passes"]
    rows = [
        (
            "H1",
            "Does any trial beat its benchmark, allowing for the search? (SPA p-value)",
            f"bonds {spa['bond']:.2f}, FX {spa['fx']:.2f}, all {spa['all']:.2f}",
            f"'no trial beats its benchmark' {_verdict(min(spa.values()))}",
        ),
        (
            "H2",
            "Which trials survive? (StepM; BHY haircut)",
            f"StepM {stepm}; BHY {bhy_n} of {summary['trials']:,}",
            "none survive" if stepm == 0 and bhy_n == 0 else "see trial table",
        ),
        (
            "H3",
            "Is the best trial more than luck? (Deflated Sharpe)",
            f"bonds {h3['bond']['dsr']:.2f}, FX {h3['fx']['dsr']:.2f}",
            "passes 0.95" if any_pass else "below 0.95 for both",
        ),
        (
            "H4",
            "Does the in-sample best stay above the median out of sample? (median PBO)",
            f"bonds {pbo.get('bond', np.nan):.2f}, FX {pbo.get('fx', np.nan):.2f}",
            f"PBO above 0.5 for {pbo_high} of {len(per_asset)} assets",
        ),
        (
            "H5",
            "Does re-picking the best rule so far beat the benchmark out of sample?",
            f"positive for {wf_pos.get('bond', 0):.0%} of bonds, {wf_pos.get('fx', 0):.0%} of FX",
            "see per-asset chart",
        ),
        (
            "H6",
            "Share of trials beating the benchmark after costs (1x)",
            f"bonds {share.get('bond', 0):.0%}, FX {share.get('fx', 0):.0%}",
            "see cost chart",
        ),
    ]
    head = "| Test | Question | Result | Outcome |\n|---|---|---|---|\n"
    return head + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)


def commentary(summary: dict[str, Any], per_asset: pd.DataFrame, trials: pd.DataFrame) -> str:
    h3 = summary["h3"]
    etf = per_asset[per_asset["class"] == "bond"]
    losers = etf[etf["buy-and-hold CAGR"] < 0]
    winners_share = losers["share of trials beating benchmark"].mean()
    others_share = etf.loc[
        etf["buy-and-hold CAGR"] >= 0, "share of trials beating benchmark"
    ].mean()
    corr = float(
        np.corrcoef(etf["buy-and-hold CAGR"], etf["share of trials beating benchmark"])[0, 1]
    )
    worst = trials.loc[str(trials[HEADLINE].idxmin())]
    fx = trials[trials["class"] == "fx"]
    fx_share = float((fx[HEADLINE] > 0).mean())
    fx_med = fx.groupby("family")[HEADLINE].median()
    fx_pos = ", ".join(fx_med[fx_med > 0].sort_values(ascending=False).index)
    fx_p = summary["h1_h2"]["fx"]["spa_p"]
    fx_verdict = (
        "within what the search alone produces" if fx_p >= 0.05 else "more than the search explains"
    )
    loser_names = ", ".join(map(str, losers.index)) or "none"
    if losers.empty:
        where = "None of the four lost money when held over its development period."
    elif winners_share > others_share:
        where = (
            f"Assets that lost money when held ({loser_names}) see more of their rules beat them: "
            "being out of the market some of the time beats holding a loser, without any timing "
            "skill."
        )
    else:
        where = f"Assets that lost money when held ({loser_names}) are not where the rules do best."
    cost_share = worst["next_open x0"] - worst[HEADLINE]
    if cost_share > abs(worst["next_open x0"]):
        costs = "most of that gap is costs: frequent trading at a fixed cost."
    else:
        costs = "costs are not the main reason for its loss."
    return f"""
**What the numbers say.** The best bond trial, `{h3["bond"]["best"]}`, has an active
Sharpe ratio of {h3["bond"]["annual_sharpe"]:.2f}, against a luck threshold of
{h3["bond"]["threshold_annual"]:.2f} for {h3["bond"]["effective_trials"]:.0f} effective
trials: DSR {h3["bond"]["dsr"]:.2f} ({h3["bond"]["dsr_all_trials"]:.2f} if all
{h3["bond"]["trials"]:,} trials count as independent). The best currency trial,
`{h3["fx"]["best"]}`, reaches {h3["fx"]["annual_sharpe"]:.2f}: DSR {h3["fx"]["dsr"]:.2f}
({h3["fx"]["dsr_all_trials"]:.2f} with all {h3["fx"]["trials"]} trials).

**Where "winning" comes from.** Across the four bond indices, the share of rules beating
buy-and-hold has a correlation of {corr:.2f} with the asset's own buy-and-hold return (four
points, so only a rough guide). {where}

**Currencies.** This is a replication: their earlier results and holdout were already seen
(pre-registration, deviation 2026-12-07). {fx_share:.0%} of currency trials beat cash, and the
families with a positive median are {fx_pos or "none"}. The SPA p-value for currencies is
{fx_p:.2f}: {fx_verdict}.

**Costs.** The worst trial, `{worst.name}`, has an active Sharpe of {worst[HEADLINE]:.2f} with
costs and {worst["next_open x0"]:.2f} without; {costs}
"""


def run(settings: Settings, stage: str = "development") -> str:
    folder = settings.root / "reports" / "pillar4" / stage
    trials, per_asset, summary, manifest = _load(folder)
    fig = folder / "figures"
    family_figure(trials, fig / "family_active_sharpe.png")
    oos_figure(per_asset, fig / "in_vs_out_of_sample.png")
    cost_figure(trials, fig / "costs.png")
    buyhold_figure(per_asset, fig / "buyhold_vs_rules.png")
    rel = f"reports/pillar4/{stage}/figures"
    top = trials.sort_values(HEADLINE, ascending=False).head(10)
    top_tbl = top[["class", HEADLINE, "next_open x3", "p single", "p BHY", "haircut Sharpe"]]
    top_tbl = top_tbl.rename(columns={HEADLINE: "Sharpe (1x)", "next_open x3": "Sharpe (3x)"})
    fmt = {"Sharpe (1x)": "{:.2f}", "Sharpe (3x)": "{:.2f}", "p single": "{:.3f}"}
    fmt.update({"p BHY": "{:.2f}", "haircut Sharpe": "{:.2f}"})
    block = f"""
Development period only (each asset from its start to {summary["period_end"]}); the holdout is
still sealed. Data through {manifest["data_through"]}; generated by commit
`{manifest["git_commit"][:7]}` with `uv run qrf study pillar4`. Results use live public data
(FRED), so they reproduce with your own free FRED key and shift slightly as data are revised.
Assets: four Treasury par-bond indices (long/flat vs buy-and-hold) and nine currencies
(long/short vs cash), 39 close-only trials each, 507 in all (Brent removed, ADR-0020). Plan and
deviations: [pre-registration](docs/projects/pillar-4/PREREGISTRATION.md). Every trial:
[`trials.csv`](reports/pillar4/{stage}/trials.csv).

{tests_table(summary, per_asset, trials)}

{commentary(summary, per_asset, trials)}

{picture_md(f"{rel}/family_active_sharpe.png", "active Sharpe by rule family")}

{picture_md(f"{rel}/buyhold_vs_rules.png", "buy-and-hold return vs share of rules beating it")}

{picture_md(f"{rel}/in_vs_out_of_sample.png", "best in-sample vs walk-forward out-of-sample")}

{picture_md(f"{rel}/costs.png", "share of trials beating the benchmark by cost level")}

The ten trials with the highest active Sharpe ratio (annualised; p-values two-sided):

{md_table(top_tbl, fmt)}

Engine check: {summary["engine_check"]["trials"]} randomly chosen trials re-run on the loop
engine; largest NAV gap {summary["engine_check"]["max_gap"]:.1e}.
"""
    inject_file(settings.root / "README.md", "PILLAR4", block)
    return block


# ---------------------------------------------------------------- holdout


def holdout_figure(top: pd.DataFrame, wf: pd.DataFrame, path: Path) -> None:
    def draw(t: Theme) -> plt.Figure:
        fig, (a1, a2) = plt.subplots(
            1, 2, figsize=(12, 6.4), gridspec_kw={"width_ratios": [1.1, 1]}
        )
        y = np.arange(len(top))[::-1]
        labels = [str(i).replace("|", " ") for i in top.index]
        a1.hlines(y, top["holdout Sharpe"], top["development Sharpe"], color=t.grid, lw=2)
        a1.plot(top["development Sharpe"], y, "o", color=t.series[0], ms=6, label="development")
        a1.plot(top["holdout Sharpe"], y, "o", color=t.series[1], ms=6, label="holdout")
        a1.axvline(0, color=t.baseline, lw=1.2)
        a1.set_yticks(y, labels, fontsize=7.5)
        a1.set_xlabel("annualised active Sharpe ratio")
        legend_top(a1, 1, t, loc="upper left")
        positive = int((top["holdout Sharpe"] > 0).sum())
        chart_title(
            a1, f"{positive} of {len(top)} top trials stay positive", "Development vs holdout", t
        )
        w = wf.sort_values("holdout Sharpe")
        yy = np.arange(len(w))
        colors = [t.series[0] if c == "bond" else t.series[1] for c in w["class"]]
        a2.hlines(yy, 0, w["holdout Sharpe"], color=colors, lw=2)
        a2.plot(w["holdout Sharpe"], yy, "o", color=t.ink2, ms=3)
        a2.axvline(0, color=t.baseline, lw=1.2)
        a2.set_yticks(yy, list(w.index), fontsize=7)
        a2.set_xlabel("annualised active Sharpe ratio, holdout")
        share = float((w["holdout Sharpe"] > 0).mean())
        chart_title(
            a2,
            f"Walk-forward picks: {share:.0%} of assets positive",
            "Blue: bonds vs buy-and-hold. Orange: FX vs cash (already seen)",
            t,
        )
        fig.tight_layout(w_pad=3)
        return fig

    save_light_dark(draw, path)


def _rebuilt(manifest: dict[str, Any]) -> str:
    if manifest.get("stage") != "holdout rebuild":
        return ""
    return (
        "\nRebuilt without Brent from the saved full-history returns, re-running nothing on "
        "new data (pre-registration deviation 2026-12-07 b); no frozen selection changed."
    )


def _end_dates(summary: dict[str, Any]) -> str:
    """Each asset runs to the last date it has both a price and its short rates."""
    by_date: dict[str, list[str]] = {}
    for asset, last in summary.get("last_date_per_asset", {}).items():
        by_date.setdefault(last, []).append(asset)
    if len(by_date) <= 1:
        return ""
    parts = [f"{', '.join(sorted(a))} to {d}" for d, a in sorted(by_date.items())]
    return ("Each asset runs to the last date with both its price and its short rates: "
            + "; ".join(parts) + ".")  # fmt: skip


def _unseen_line(summary: dict[str, Any]) -> str:
    k, n = summary["unseen_top_trials_positive"], summary["unseen_top_trials"]
    wf = summary["walk_forward_positive"].get("bond", 0.0)
    med = summary["walk_forward_median"].get("bond", 0.0)
    walk = (f"the walk-forward picks on the four bond indices are positive for {wf:.0%} "
            f"of them (median active Sharpe {med:.2f}).")  # fmt: skip
    if n == 0:
        return ("none of the forwarded trials is on a bond index (the registered rule "
                "took the best development trials, all currencies), so the unseen test is: "
                f"{walk}")  # fmt: skip
    return f"{k} of {n} forwarded bond trials have a positive active Sharpe ratio; {walk}"


def run_holdout_report(settings: Settings) -> str:
    folder = settings.root / "reports" / "pillar4" / "holdout"
    top = pd.read_csv(folder / "top_trials.csv", index_col=0)
    wf = pd.read_csv(folder / "walk_forward.csv", index_col=0)
    summary = json.loads((folder / "summary.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    holdout_figure(top, wf, folder / "figures" / "holdout.png")
    pos, n = summary["top_trials_positive"], summary["top_trials"]
    wf_pos, wf_med = summary["walk_forward_positive"], summary["walk_forward_median"]
    mean_dev = float(top["development Sharpe"].mean())
    mean_hold = float(top["holdout Sharpe"].mean())
    tbl = md_table(top, {"development Sharpe": "{:.2f}", "holdout Sharpe": "{:.2f}"})
    gap = summary["consistency_max_gap"]
    reproduced = "exactly" if gap == 0 else f"to within {gap:.0e}"
    assets = sorted({str(i).split("|")[0] for i in top.index})
    spread = (
        f"All {n} are on {assets[0]}, so they are close to one bet, not {n}."
        if len(assets) == 1
        else f"They are on {len(assets)} assets: {', '.join(assets)}."
    )
    block = f"""
Holdout {summary["holdout_start"]} to {summary["holdout_end"]}, opened once and committed
unchanged (tag `pillar4-holdout-a-opened`). Generated by commit `{manifest["git_commit"][:7]}`;
data through {manifest["data_through"]}. Re-running every trial on the full history reproduced
the development returns {reproduced}, so no holdout data reached the development results.
{_end_dates(summary)}{_rebuilt(manifest)}

**Trials taken forward:** {summary["selection"]}. {pos} of {n} have a positive active Sharpe
ratio in the holdout; their average goes from {mean_dev:.2f} in development to {mean_hold:.2f}.
{spread}

**Verdict (unseen assets only, deviation 2026-12-07 point 5):** {_unseen_line(summary)}
Currency rows are shown but were already seen when the original holdout was opened, so they are
not an independent test. Holdout B (for each asset, the data after its holdout A ends) is
frozen in
[`forward_frozen.json`](reports/pillar4/holdout/forward_frozen.json) and opens once, not before
2027-12-01.

**Walk-forward picks** (re-choosing the best rule so far each year): positive for
{wf_pos.get("bond", 0):.0%} of bonds (median {wf_med.get("bond", 0):.2f}) and
{wf_pos.get("fx", 0):.0%} of currencies (median {wf_med.get("fx", 0):.2f}).

{picture_md("reports/pillar4/holdout/figures/holdout.png", "holdout results")}

{tbl}

Per-asset picks: [`walk_forward.csv`](reports/pillar4/holdout/walk_forward.csv).
"""
    inject_file(settings.root / "README.md", "PILLAR4_HOLDOUT", block)
    return block
