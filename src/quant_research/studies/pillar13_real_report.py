"""Pillar 13 real-data results: tables, charts and README text, all from the saved CSVs.

Every sentence with a number is built from the result tables; nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import md_table  # noqa: E402
from quant_research.studies import pillar11_real_data as p11  # noqa: E402
from quant_research.studies import pillar13_real_data as d  # noqa: E402
from quant_research.studies.pillar13_real_run import RULES  # noqa: E402

FIG_TESTS = "reports/pillar13/figures/real_h1_h2.png"
FIG_MAP = "reports/pillar13/figures/real_regime_map.png"
EVENT_WINDOW = pd.Timedelta(days=31)  # a break "near" an event: within a month of its span
CAP_TRIGGER = FAIL_TRIGGER = 0.05
P11_REFITS = "reports/pillar11/real/failed_refits.csv"
X3_H1 = "three states: regime targeting minus GARCH-t targeting"
X3_H2 = "three states: binary regime minus binary threshold"


def load(folder: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))}


def _conf(r: dict[str, pd.DataFrame], test: str) -> pd.DataFrame:
    t = r["tests"]
    x = t[(t["test"] == test) & (t["part"] == "all")].set_index("series")
    return x.reindex(list(d.SERIES))


def _sig_counts(x: pd.DataFrame) -> tuple[int, int, int]:
    """Holm-significant rises, falls, and the number of positive differences."""
    sig = x["p_holm"] < d.ALPHA
    return (int((sig & (x["diff"] > 0)).sum()), int((sig & (x["diff"] < 0)).sum()),
            int((x["diff"] > 0).sum()))  # fmt: skip


def _num(v: object, fmt: str) -> str:
    """A formatted number, or "n/a" where the plan's measure is undefined (a flat rule)."""
    x = float(v)  # type: ignore[arg-type]
    return "n/a" if np.isnan(x) else fmt.format(x)


def tests_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for lab in d.SERIES:
        row: dict[str, object] = {"series": lab}
        for test in ("H1", "H2"):
            x = _conf(r, test).loc[lab]
            if pd.isna(x["diff"]):
                row[f"{test} diff [95% CI]"] = "not computable"
            else:
                row[f"{test} diff [95% CI]"] = (f"{x['diff']:+.2f} [{x['ci_low']:+.2f}, "
                                                f"{x['ci_high']:+.2f}]")  # fmt: skip
            row[f"{test} Holm p"] = f"{x['p_holm']:.2f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("series")


def _text(df: pd.DataFrame, fmt: str | dict[str, str]) -> pd.DataFrame:
    """Every cell as text so undefined values print as "n/a"."""
    out = df.copy().astype(object)
    for c in df.columns:
        f = fmt.get(str(c), "{:.2f}") if isinstance(fmt, dict) else fmt
        out[c] = [_num(v, f) for v in df[c]]
    return out


def not_computable(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every comparison recorded as not computable (owner's decision, 2026-12-26)."""
    t = r["tests"]
    x = t[~t["computable"].astype(bool)]
    cols = ["series", "test", "part", "states", "reason"]
    return x[cols].astype(str).set_index("series")


def sharpe_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    m = r["metrics"]
    m = m[(m["states"] == d.HEADLINE_STATES) & (m["cost_mult"] == 1.0)]
    out = m.pivot(index="series", columns="rule", values="sharpe").reindex(list(d.SERIES))
    return out[list(RULES)]


def _median_sharpe(r: dict[str, pd.DataFrame], mult: float) -> pd.Series:
    m = r["metrics"]
    m = m[(m["states"] == d.HEADLINE_STATES) & (m["cost_mult"] == mult)]
    return m.groupby("rule")["sharpe"].median().reindex(list(RULES))


def cost_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = pd.DataFrame({f"{mult:g}x": _median_sharpe(r, mult) for mult in d.COST_MULTIPLIERS})
    out.index.name = "rule (median Sharpe over 16 series)"
    return out


RISK_COLS = {"ann_vol": "ann. vol", "vol_of_vol": "vol of vol", "skew": "skew",
             "max_dd_matched": "max drawdown (10% vol)",
             "worst_1pct_matched": "worst 1% day (10% vol)",
             "turnover": "daily turnover", "avg_leverage": "avg leverage",
             "at_cap": "days at cap", "invested": "days invested"}  # fmt: skip
RISK_FMT = {"ann. vol": "{:.1%}", "vol of vol": "{:.2f}", "skew": "{:+.2f}",
            "max drawdown (10% vol)": "{:.0%}", "worst 1% day (10% vol)": "{:.2%}",
            "daily turnover": "{:.1%}", "avg leverage": "{:.2f}", "days at cap": "{:.1%}",
            "days invested": "{:.0%}"}  # fmt: skip


def risk_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Medians over the series that have the measure (a flat rule has no skew, for example)."""
    m = r["metrics"]
    m = m[(m["states"] == d.HEADLINE_STATES) & (m["cost_mult"] == 1.0)]
    out = m.groupby("rule")[list(RISK_COLS)].median().reindex(list(RULES)).rename(columns=RISK_COLS)
    out.index.name = "rule (median over 16 series)"
    return out


def exploratory_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Uncorrected counts for every non-confirmatory comparison (never a claim)."""
    t = r["tests"]
    rows = []
    labels = {("X3-H1", "all"): X3_H1, ("X3-H2", "all"): X3_H2,
              ("X-EWMA", "all"): "regime targeting minus EWMA targeting",
              ("H1", "before 2008"): "H1 before 2008", ("H1", "2008 on"): "H1 2008 on",
              ("H2", "before 2008"): "H2 before 2008", ("H2", "2008 on"): "H2 2008 on",
              ("H1", "costs 0x"): "H1 at 0x costs", ("H1", "costs 2x"): "H1 at 2x costs",
              ("H1", "costs 3x"): "H1 at 3x costs", ("H2", "costs 0x"): "H2 at 0x costs",
              ("H2", "costs 2x"): "H2 at 2x costs",
              ("H2", "costs 3x"): "H2 at 3x costs"}  # fmt: skip
    for (test, part), name in labels.items():
        x = t[(t["test"] == test) & (t["part"] == part)]
        if x.empty:
            continue  # no series had enough days in that part
        up = int(((x["p_value"] < 0.05) & (x["diff"] > 0)).sum())
        down = int(((x["p_value"] < 0.05) & (x["diff"] < 0)).sum())
        # counts kept as text so the table does not print them as floats
        rows.append({"comparison": name, "series": str(int(x["computable"].astype(bool).sum())),
                     "median difference": float(x["diff"].median()),
                     "positive": str(int((x["diff"] > 0).sum())),
                     "p < 0.05 (uncorrected), up": str(up),
                     "p < 0.05 (uncorrected), down": str(down)})  # fmt: skip
    return pd.DataFrame(rows).set_index("comparison")


def event_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For each registered event, how many series have a PELT break within a month of it,
    out of the series whose data cover it."""
    cp = r["change_points"]
    cp = cp[cp["method"] == "PELT"].assign(date=lambda x: pd.to_datetime(x["date"]))
    first = pd.to_datetime(r["sample"].set_index("series")["returns_from"])
    rows = []
    for name, a, b in d.EVENTS:
        lo, hi = pd.Timestamp(a) - EVENT_WINDOW, pd.Timestamp(b) + EVENT_WINDOW
        covered = [lab for lab in d.SERIES if first[lab] <= lo]
        hit = cp[(cp["date"] >= lo) & (cp["date"] <= hi) & cp["series"].isin(covered)]
        rows.append({"event": name, "dates": a if a == b else f"{a} to {b}",
                     "series covering it": str(len(covered)),
                     "with a PELT break within a month": str(hit["series"].nunique())})  # fmt: skip
    return pd.DataFrame(rows).set_index("event")


def deviation_checks(r: dict[str, pd.DataFrame]) -> list[str]:
    """The trigger the plan names (more than 5% failed refits), plus days at the cap."""
    out = []
    f = r["refits"]
    for _, x in f[f["failed"] > FAIL_TRIGGER * f["refits"]].iterrows():
        out.append(f"{x['model']} on {x['series']}: {int(x['failed'])} of {int(x['refits'])} "
                   "refits failed")  # fmt: skip
    m = r["metrics"]
    capped = m[(m["cost_mult"] == 1.0) & (m["at_cap"] > CAP_TRIGGER)]
    for _, x in capped.iterrows():
        out.append(f"{x['rule']} ({int(x['states'])} states) on {x['series']}: "
                   f"{x['at_cap']:.1%} of days at the 4x cap")  # fmt: skip
    return out


# ---------------------------------------------------------------- charts


def _tests_figure(r: dict[str, pd.DataFrame], t: Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True)
    ys = np.arange(len(d.SERIES))[::-1]
    names = {"H1": "H1: regime targeting minus GARCH-t targeting",
             "H2": "H2: binary regime minus binary threshold"}  # fmt: skip
    for ax, test, c in zip(axes, ("H1", "H2"), (t.series[0], t.series[1]), strict=True):
        x = _conf(r, test)
        err = np.vstack([x["diff"] - x["ci_low"], x["ci_high"] - x["diff"]])
        ax.errorbar(x["diff"], ys, xerr=err, fmt="none", ecolor=c, lw=1.3, capsize=2.5)
        sig = (x["p_holm"] < d.ALPHA).to_numpy()
        ax.scatter(x["diff"][~sig], ys[~sig], s=30, facecolor=t.surface, edgecolor=c, lw=1.4,
                   zorder=3)  # fmt: skip
        ax.scatter(x["diff"][sig], ys[sig], s=30, color=c, zorder=3)
        for y in ys[x["diff"].isna().to_numpy()]:
            ax.text(0.0, y, "  not computable", va="center", ha="left", fontsize=8,
                    color=t.ink2)  # fmt: skip
        ref_line(ax, x=0.0, t=t)
        ax.set_title(names[test], fontsize=9.5, color=t.ink2, loc="left", pad=6,
                     fontweight="normal")  # fmt: skip
        ax.set_xlabel("difference in net Sharpe ratio (1x costs)")
        ax.grid(axis="x", visible=True)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, list(d.SERIES))
    handles = [Line2D([], [], ls="none", marker="o", color=t.ink2, label="Holm p < 0.05"),
               Line2D([], [], ls="none", marker="o", markerfacecolor=t.surface,
                      markeredgecolor=t.ink2, label="not significant")]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, labelcolor=t.ink2,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))  # fmt: skip
    fig.suptitle("Regime rules against their baselines, 16 series, with 95% intervals",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=t.ink)  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


def _map_figure(r: dict[str, pd.DataFrame], t: Theme) -> plt.Figure:
    sm = r["smoothed_monthly"].assign(month=lambda x: pd.to_datetime(x["month"]))
    grid = sm.pivot(index="series", columns="month", values="p_turbulent")
    grid = grid.reindex(list(d.SERIES))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    cmap = LinearSegmentedColormap.from_list("seq", [t.surface, t.series[1]])
    x = mdates.date2num(pd.DatetimeIndex(grid.columns).to_pydatetime())
    mesh = ax.pcolormesh(np.append(x, x[-1] + 31), np.arange(len(grid) + 1), grid.to_numpy(),
                         cmap=cmap, vmin=0, vmax=1, shading="flat")  # fmt: skip
    cp = r["change_points"]
    cp = cp[cp["method"] == "PELT"]
    pos = {lab: i + 0.5 for i, lab in enumerate(grid.index)}
    ax.scatter(mdates.date2num(pd.to_datetime(cp["date"]).dt.to_pydatetime()),
               cp["series"].map(pos), marker="|", s=40, color=t.ink, lw=1.0,
               label="PELT break")  # fmt: skip
    ax.set_yticks(np.arange(len(grid)) + 0.5, list(grid.index))
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.grid(False)
    bar = fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.03)
    bar.set_label("smoothed probability of the turbulent state", color=t.ink2)
    bar.outline.set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.06), frameon=False, labelcolor=t.ink2)
    sub = "Full-sample two-state fits, monthly averages; description only, never traded"
    chart_title(ax, "When each series was in its turbulent state", sub, t)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- text


def _through(r: dict[str, pd.DataFrame]) -> str:
    s = r["sample"].assign(asset=lambda x: x["series"].map(p11.asset_class))
    last = s.groupby("asset")["returns_to"].max()
    return f"{last['fx']} (FX fixings) and {last['treasury']} (Treasury yields)"


def _notes(r: dict[str, pd.DataFrame], root: Path) -> str:
    h1, h2 = _conf(r, "H1"), _conf(r, "H2")
    u1, d1, p1 = _sig_counts(h1)
    u2, d2, p2 = _sig_counts(h2)
    cost = cost_table(r)
    ex = exploratory_table(r)
    fit = r["full_sample_fit"]
    ratio = (fit["sigma_turbulent"] / fit["sigma_calm"]).median()
    nc = not_computable(r)
    conf_nc = int((nc["part"] == "all").sum()) if len(nc) else 0
    lines = [
        "- **Power:** the plan expected a null result. In simulation the gain of regime "
        "targeting over GARCH-t targeting was a few hundredths of a Sharpe ratio, which a "
        "per-series bootstrap usually cannot detect, so a non-significant result here means "
        '"not shown", not "no effect".',
        f"- **Not computable:** {len(nc)} comparisons ({conf_nc} of them H1 or H2 on the whole "
        "period, each counted as p = 1 in the Holm family), because a rule was out of the "
        "market on every day of the window.",
        f"- **H1** (regime targeting against GARCH-t targeting): significant after Holm on "
        f"{u1 + d1} of 16 series ({u1} better, {d1} worse). The difference is positive on {p1} "
        f"of {h1['diff'].notna().sum()} computable series; median "
        f"{h1['diff'].median():+.2f} Sharpe; smallest Holm p {h1['p_holm'].min():.2f}.",
        f"- **H2** (binary regime against binary threshold): significant after Holm on "
        f"{u2 + d2} of 16 series ({u2} better, {d2} worse). Positive on {p2} of "
        f"{h2['diff'].notna().sum()} computable series; median {h2['diff'].median():+.2f}; "
        f"smallest Holm p {h2['p_holm'].min():.2f}. The smallest uncorrected p-value of the "
        f"32 tests is {min(h1['p_value'].min(), h2['p_value'].min()):.3f}.",
        "- **Costs:** median net Sharpe of regime targeting at 0x, 1x, 2x and 3x costs: "
        + ", ".join(f"{v:.2f}" for v in cost.loc["regime targeting"])
        + "; of GARCH-t "
        "targeting: " + ", ".join(f"{v:.2f}" for v in cost.loc["GARCH-t targeting"]) + ".",
        f"- **Three states** (exploratory): the H1 difference is positive on "
        f"{ex.loc[X3_H1, 'positive']!s} of 16 series and the H2 difference on "
        f"{ex.loc[X3_H2, 'positive']!s} of 16.",
        f"- **Regimes:** the full-sample two-state fits put the turbulent state's volatility at "
        f"a median {ratio:.1f} times the calm state's.",
        *_refit_notes(r, root),
    ]
    return "\n".join(lines)


def _refit_notes(r: dict[str, pd.DataFrame], root: Path) -> list[str]:
    """Refit health: the regime model's own failure rate (the plan's 5% trigger), warm refits
    stopped by the iteration cap, and whether the GARCH-t failures are Pillar 11's."""
    f = r["refits"]
    reg = f[f["model"].str.endswith("-state")]
    worst = reg.assign(rate=reg["failed"] / reg["refits"]).sort_values("rate").iloc[-1]
    capped = {m: g["warm_at_cap"].sum() / g["refits"].sum() for m, g in reg.groupby("model")}
    out = [
        f"- **Refits:** the regime model's highest failed-refit rate is {worst['rate']:.1%} "
        f"({worst['model']!s}, {worst['series']!s}), so the plan's 5% trigger is not reached. "
        "Warm refits stopped by the 50-iteration cap before converging: "
        + ", ".join(f"{v:.0%} ({m!s})" for m, v in sorted(capped.items()))
        + "."
    ]
    p11 = root / P11_REFITS
    if p11.exists():
        q = pd.read_csv(p11)
        q = q[(q["window"] == "expanding") & (q["model"] == "GARCH-t")].set_index("series")
        g = f[f["model"] == "GARCH-t"].set_index("series")
        same = bool((q.loc[g.index, "failed"] == g["failed"]).all())
        out.append(f"- **GARCH-t baseline failures** are {'the same' if same else 'not the same'}"
                   " as in Pillar 11's registered run, series by series"
                   f" ({int(g['failed'].sum())} failed refits in total).")  # fmt: skip
    return out


def _nc_block(r: dict[str, pd.DataFrame]) -> str:
    nc = not_computable(r)
    if nc.empty:
        return "Every registered comparison could be computed."
    return ("**Comparisons recorded as not computable** (see the pre-registration's "
            "Deviations section):\n\n" + md_table(nc))  # fmt: skip


def block(folder: Path) -> str:
    r = load(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    root = folder.parents[2]
    save_light_dark(lambda t: _tests_figure(r, t), root / FIG_TESTS)
    save_light_dark(lambda t: _map_figure(r, t), root / FIG_MAP)
    devs = deviation_checks(r)
    dev_text = ("No refit failure rate above 5% and no rule above 5% of days at the leverage cap."
                if not devs else "Checks that tripped (listed in the pre-registration's "
                "Deviations section): " + "; ".join(devs) + ".")  # fmt: skip
    two = "{:.2f}"
    risk_md = md_table(_text(risk_table(r), RISK_FMT))
    return f"""
### Step 13.5: real data (pre-registered)

Plan: [pre-registration](docs/projects/pillar-13/PREREGISTRATION.md), tagged
`pillar13-preregistration` before any real-data statistic. Regenerate with
`uv run qrf study pillar13-real`. Data through {_through(r)}; the results reproduce with your
own free FRED key and will move as new data arrives. Run from commit
`{str(manifest.get("git_commit", ""))[:7]}`. The forward holdout (returns from
{d.HOLDOUT_START:%Y-%m-%d}) is frozen and opens once, not before {d.HOLDOUT_OPENS}.

Two-state model refitted every 21 days on an expanding window from the first 1,000 returns;
rules use next-day filtered probabilities only. One Holm family of 32 tests (16 series, H1 and
H2), paired stationary bootstrap of the Sharpe difference at 1x costs.

{picture_md(FIG_TESTS, "Sharpe differences of the regime rules against their baselines by series")}

{md_table(tests_table(r))}

**Net Sharpe ratio by rule** (1x costs):

{md_table(_text(sharpe_table(r), two))}

**Risk and trading** (medians over the 16 series, 1x costs):

{risk_md}

**Costs:**

{md_table(_text(cost_table(r), two))}

**Exploratory** (never confirmatory; counts use uncorrected p-values):

{md_table(exploratory_table(r), {"median difference": "{:+.2f}"})}

{_notes(r, root)}

{dev_text}

{_nc_block(r)}

**Change points and regimes, description only:**

{picture_md(FIG_MAP, "smoothed turbulent-state probability by series and month with PELT breaks")}

{md_table(event_table(r))}

Dated next-day regime probabilities for every series are in `reports/pillar13/real/forecasts/`.
Nothing has been logged to the Pillar 12 ledger yet.
"""
