"""Pillar 11 real-data results: tables, charts and the README text, all from saved CSVs.

Every sentence with a number is built from the result tables; nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import (  # noqa: E402
    Theme,
    diverging_cmap,
    legend_top,
    picture_md,
    ref_line,
    save_light_dark,
)
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import md_table  # noqa: E402
from quant_research.studies import pillar11_real_data as d  # noqa: E402
from quant_research.studies.pillar11_real_run import BENCH, TARGET_MODEL  # noqa: E402

FIG_DM = "reports/pillar11/figures/real_qlike_vs_garch.png"
FIG_VT = "reports/pillar11/figures/real_vol_targeting.png"
ALPHA = d.ALPHA


def _load(folder: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))}


def _qlike1(r: dict[str, pd.DataFrame], loss: str = "QLIKE") -> pd.DataFrame:
    m = r["mean_loss"]
    q = m[(m["loss"] == loss) & (m["horizon"] == 1)]
    return q.pivot(index="series", columns="model", values="mean_loss").reindex(list(d.SERIES))


def models(r: dict[str, pd.DataFrame]) -> list[str]:
    return list(dict.fromkeys(r["mean_loss"]["model"]))


# ---------------------------------------------------------------- H1 to H3


def h1_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    q = _qlike1(r)
    mcs = r["mcs"][r["mcs"]["loss"] == "QLIKE"]
    s = r["sample"].set_index("series")
    first = s["first_origin"].astype(str).to_dict()
    count = s["n_origins"].astype(int).to_dict()
    rows = []
    for lab in d.SERIES:
        inc = mcs[(mcs["series"] == lab) & mcs["included"]]["model"].tolist()
        rows.append({
            "series": lab,
            "scored from": first[lab][:10],
            "origins": f"{count[lab]:,}",
            "lowest QLIKE": str(q.loc[lab].idxmin()),
            "models in MCS": len(inc),
            f"{BENCH} in MCS": "yes" if BENCH in inc else "no",
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("series")


def _sig(dm: pd.DataFrame, tag: str) -> pd.DataFrame:
    x = dm[dm["test"] == tag].copy()
    x["better"] = (x["p_holm"] < ALPHA) & (x["mean_diff"] < 0)  # model loss below the benchmark
    x["worse"] = (x["p_holm"] < ALPHA) & (x["mean_diff"] > 0)
    return x


def h2_table(r: dict[str, pd.DataFrame], loss: str = "QLIKE") -> pd.DataFrame:
    x = _sig(r["dm"], f"H2-{loss}")
    out = x.groupby("model").agg(
        better=("better", "sum"),
        worse=("worse", "sum"),
        lower_loss=("mean_diff", lambda v: int((v < 0).sum())),
    )
    out = out.reindex([m for m in models(r) if m != BENCH])
    out.columns = [f"beats {BENCH} (Holm 5%)", f"loses to {BENCH} (Holm 5%)",
                   f"lower mean loss than {BENCH}"]  # fmt: skip
    out.index.name = f"model (of 16 series, {loss}, 1 day)"
    return out.astype(int)


def _dm_figure(r: dict[str, pd.DataFrame], t: Theme) -> plt.Figure:
    q = _qlike1(r)
    others = [m for m in models(r) if m != BENCH]
    diff = q[others].sub(q[BENCH], axis=0)
    x = _sig(r["dm"], "H2-QLIKE").set_index(["series", "model"])
    lim = float(np.nanquantile(np.abs(diff.to_numpy()), 0.95)) or 1e-3
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    im = ax.imshow(diff.to_numpy(), cmap=diverging_cmap(t), vmin=-lim, vmax=lim, aspect="auto")
    for i, lab in enumerate(diff.index):
        for j, m in enumerate(others):
            if bool(x.loc[(lab, m), "better"]) or bool(x.loc[(lab, m), "worse"]):
                ax.text(j, i, "*", ha="center", va="center", color=t.ink, fontsize=12)
    ax.set_xticks(range(len(others)), others, rotation=30, ha="right")
    ax.set_yticks(range(len(diff.index)), list(diff.index))
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(f"mean QLIKE minus {BENCH}'s (below 0 = better)", color=t.ink2)
    cb.outline.set_visible(False)
    sub = "Out of sample; * = significant after Holm across 128 tests"
    chart_title(ax, f"1-day QLIKE of each model relative to {BENCH}", sub, t)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- H4 and H5


def vt_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    m = r["vt_metrics"]
    one = m[m["cost_mult"] == 1.0]
    tests = r["vt_tests"]
    rows = []
    for lab in d.SERIES:
        b = one[(one["series"] == lab) & (one["strategy"] == "buy and hold")].iloc[0]
        v = one[(one["series"] == lab) & (one["strategy"] == TARGET_MODEL)].iloc[0]
        h4 = tests[(tests["series"] == lab) & (tests["test"] == "H4 sharpe")].iloc[0]
        rows.append({
            "series": lab,
            "Sharpe, buy and hold": f"{b['sharpe']:.2f}",
            "Sharpe, targeted": f"{v['sharpe']:.2f}",
            "difference [95% CI]": f"{h4['diff']:+.2f} [{h4['ci_low']:+.2f}, {h4['ci_high']:+.2f}]",
            "Holm p": f"{h4['p_holm']:.2f}",
            "vol of vol": f"{b['vol_of_vol']:.2f} to {v['vol_of_vol']:.2f}",
            "worst 1% day (10% vol)": (
                f"{b['worst_1pct_matched']:.2%} to {v['worst_1pct_matched']:.2%}"
            ),
            "avg leverage": f"{v['avg_leverage']:.2f}",
            "days at cap": f"{v['at_cap']:.1%}",
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("series")


def _vt_figure(r: dict[str, pd.DataFrame], t: Theme) -> plt.Figure:
    m = r["vt_metrics"]
    one = m[m["cost_mult"] == 1.0]
    labs = list(d.SERIES)
    y = np.arange(len(labs))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    for ax, key, xlabel in ((axes[0], "sharpe", "Sharpe ratio after 1x costs"),
                            (axes[1], "vol_of_vol", "volatility of volatility")):  # fmt: skip
        b = one[one["strategy"] == "buy and hold"].set_index("series").loc[labs, key]
        v = one[one["strategy"] == TARGET_MODEL].set_index("series").loc[labs, key]
        ax.hlines(y, np.minimum(b, v), np.maximum(b, v), color=t.grid, lw=2, zorder=1)
        ax.scatter(b, y, color=t.series[1], s=28, zorder=2, label="buy and hold")
        ax.scatter(v, y, color=t.series[0], s=28, zorder=3, label=f"targeted ({TARGET_MODEL})")
        ax.set_xlabel(xlabel)
        if key == "sharpe":
            ref_line(ax, x=0.0, t=t)
    axes[0].set_yticks(y, labs)
    legend_top(axes[1], t=t, loc="lower right")
    chart_title(axes[0], "Vol targeting: Sharpe ratio and stability of risk",
                "Daily rebalancing on 1-day forecasts, 1x costs", t)  # fmt: skip
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- text


def _through(settings: Settings) -> str:
    """Last date of the FX fixings and of the Treasury indices, which end on different days."""
    last = {lab: d.forecast_returns(settings, lab).index[-1] for lab in d.SERIES}
    fx = min(v for k, v in last.items() if d.asset_class(k) == "fx")
    ust = min(v for k, v in last.items() if d.asset_class(k) == "treasury")
    return f"{fx:%Y-%m-%d} (FX fixings) and {ust:%Y-%m-%d} (Treasury yields)"


def _h_notes(r: dict[str, pd.DataFrame]) -> str:
    h1 = h1_table(r)
    fx = [s for s in d.SERIES if d.asset_class(s) == "fx"]
    in_all = h1[f"{BENCH} in MCS"] == "yes"
    h2 = _sig(r["dm"], "H2-QLIKE")
    h3 = _sig(r["dm"], "H3-QLIKE")
    h2m = _sig(r["dm"], "H2-MSE")
    best = h1["lowest QLIKE"].value_counts()
    lines = [
        f"- **H1:** {BENCH} is in the 90% Model Confidence Set for {int(in_all.sum())} of 16 "
        f"series ({int(in_all.loc[fx].sum())} of {len(fx)} currencies, "
        f"{int(in_all.drop(fx).sum())} of {16 - len(fx)} Treasuries). The model with the "
        f"lowest mean QLIKE is most often {best.index[0]} ({int(best.iloc[0])} series).",
        f"- **H2:** {int(h2['better'].sum())} of the {len(h2)} model and series comparisons "
        f"with {BENCH} ({h2['model'].nunique()} models times {h2['series'].nunique()} series) "
        f"beat it after Holm and {int(h2['worse'].sum())} lose to it. With MSE (secondary): "
        f"{int(h2m['better'].sum())} beat it and {int(h2m['worse'].sum())} lose.",
        f"- **H3:** GJR-t beats GARCH-t after Holm in {int(h3['better'].sum())} of 16 series "
        f"and loses in {int(h3['worse'].sum())}; its mean QLIKE is lower in "
        f"{int((h3['mean_diff'] < 0).sum())}.",
    ]
    return "\n".join(lines)


def _count_names(n: int, word: str, names: list[str]) -> str:
    return f"{n} {word}{'s' if n != 1 else ''} ({', '.join(names)})"


def _positive_note(n_pos: int, n_pos_sig: int) -> str:
    """'3, none of them significant', '1, not significant', 'none' and so on."""
    if n_pos == 0:
        return "none"
    if n_pos == 1:
        return "1, significant" if n_pos_sig else "1, not significant"
    k = "none" if n_pos_sig == 0 else "all" if n_pos_sig == n_pos else str(n_pos_sig)
    return f"{n_pos}, {k} of them significant"


def sharpe_change_text(h4: pd.DataFrame) -> str:
    """H4 sentence: how many Sharpe changes are significant after Holm and in which direction.

    Input: one row per series with `series`, `diff` (targeted minus buy and hold Sharpe) and
    `p_holm`. The direction of the significant changes is stated, so a reader can't take the
    count of positive differences for the count of significant gains.
    """
    n = len(h4)
    sig = h4["p_holm"] < ALPHA
    up = h4.loc[sig & (h4["diff"] > 0), "series"].tolist()
    down = h4.loc[sig & (h4["diff"] < 0), "series"].tolist()
    n_sig, n_pos = int(sig.sum()), int((h4["diff"] > 0).sum())
    if n_sig == 0:
        head = f"changes the Sharpe ratio significantly after Holm in none of the {n} series."
    else:
        if not up:
            how = f"all {n_sig} are falls" if n_sig > 1 else "it is a fall"
            how += f" ({', '.join(down)})"
        elif not down:
            how = f"all {n_sig} are rises" if n_sig > 1 else "it is a rise"
            how += f" ({', '.join(up)})"
        else:
            rises, falls = _count_names(len(up), "rise", up), _count_names(len(down), "fall", down)
            how = f"they are {rises} and {falls}"
        head = (f"changes the Sharpe ratio significantly after Holm in {n_sig} of {n} series, "
                f"and {how}.")  # fmt: skip
    return f"{head} The difference is positive in {_positive_note(n_pos, len(up))}."


def _vt_notes(r: dict[str, pd.DataFrame]) -> str:
    t = r["vt_tests"]
    h4 = t[t["test"] == "H4 sharpe"]
    vv = t[t["test"] == "H5 vol of vol"]
    w1 = t[t["test"] == "H5 worst 1% (matched)"]
    m = r["vt_metrics"]
    g = m[m["strategy"] == TARGET_MODEL].groupby("cost_mult")["sharpe"].median()
    b = m[m["strategy"] == "buy and hold"].groupby("cost_mult")["sharpe"].median()
    cap = m[(m["strategy"] == TARGET_MODEL) & (m["cost_mult"] == 1.0)]
    lines = [
        f"- **H4:** targeting with {TARGET_MODEL} {sharpe_change_text(h4)} Median Sharpe "
        f"{g.loc[1.0]:.2f} targeted against {b.loc[1.0]:.2f} buy and hold.",
        f"- **H5:** volatility of volatility falls in {int((vv['diff'] < 0).sum())} of 16 series "
        f"(95% interval below zero in {int((vv['ci_high'] < 0).sum())}); the worst 1% day at "
        f"matched volatility is milder in {int((w1['diff'] > 0).sum())} (interval above zero in "
        f"{int((w1['ci_low'] > 0).sum())}).",
        "- **Costs:** median targeted Sharpe at 0x, 1x, 2x and 3x costs: "
        + ", ".join(f"{g.loc[k]:.2f}" for k in d.COST_MULTIPLIERS)
        + f". Average daily turnover {cap['turnover'].median():.1%} of notional (median).",
    ]
    return "\n".join(lines)


def deviation_checks(r: dict[str, pd.DataFrame]) -> list[str]:
    """The two conditions the plan says must be listed as deviations if they occur."""
    out = []
    fr = r["failed_refits"]
    fr = fr[fr["window"] == "expanding"]  # the registered forecasts
    bad = fr[fr["failed"] > 0.05 * fr["refits"]]
    for _, x in bad.iterrows():
        out.append(f"{x['model']} on {x['series']} ({x['window']} window): {int(x['failed'])} of "
                   f"{int(x['refits'])} refits failed")  # fmt: skip
    m = r["vt_metrics"]
    capped = m[(m["cost_mult"] == 1.0) & (m["strategy"] != "buy and hold") & (m["at_cap"] > 0.05)]
    for _, x in capped.iterrows():
        out.append(f"{x['strategy']} on {x['series']}: {x['at_cap']:.1%} of days at the 4x cap")
    return out


def _counts(r: dict[str, pd.DataFrame], prefix: str) -> dict[str, int]:
    """The confirmatory headline counts, from one set of tables (registered or sensitivity)."""
    mcs = r[f"{prefix}mcs"]
    q = mcs[(mcs["loss"] == "QLIKE") & (mcs["model"] == BENCH)]
    h2 = _sig(r[f"{prefix}dm"], "H2-QLIKE")
    h3 = _sig(r[f"{prefix}dm"], "H3-QLIKE")
    t = r[f"{prefix}vt_tests"]
    h4 = t[t["test"] == "H4 sharpe"]
    vv = t[t["test"] == "H5 vol of vol"]
    w1 = t[t["test"] == "H5 worst 1% (matched)"]
    return {
        f"H1: series with {BENCH} in the MCS": int(q["included"].sum()),
        f"H2: comparisons beating {BENCH} (Holm)": int(h2["better"].sum()),
        f"H2: comparisons losing to {BENCH} (Holm)": int(h2["worse"].sum()),
        "H3: series where GJR-t beats GARCH-t (Holm)": int(h3["better"].sum()),
        "H3: series where GJR-t loses to GARCH-t (Holm)": int(h3["worse"].sum()),
        "H4: series with a significant Sharpe change (Holm)": int((h4["p_holm"] < ALPHA).sum()),
        "H4: series with a higher targeted Sharpe": int((h4["diff"] > 0).sum()),
        "H5: series where volatility of volatility falls": int((vv["diff"] < 0).sum()),
        "H5: series with a milder worst 1% day": int((w1["diff"] > 0).sum()),
    }


def sensitivity_table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a, b = _counts(r, ""), _counts(r, "sens_")
    out = pd.DataFrame({"as registered": a, "boundary fits accepted": b})
    out.index.name = "count (of 16 series, or 128 comparisons for H2)"
    return out


def _sensitivity_text(r: dict[str, pd.DataFrame]) -> str:
    if "sens_dm" not in r:
        return ""
    tab = sensitivity_table(r)
    changed = tab[tab["as registered"] != tab["boundary fits accepted"]]
    fr = r["failed_refits"]
    left = fr[fr["window"] == "expanding_boundary"]
    worst = left.assign(share=left["failed"] / left["refits"]).sort_values("share").iloc[-1]
    verdict = ("No count changes." if changed.empty else
               f"{len(changed)} of {len(tab)} counts change: "
               + "; ".join(f"{i} {int(x['as registered'])} to {int(x['boundary fits accepted'])}"
                           for i, x in changed.iterrows()) + ".")  # fmt: skip
    return f"""
**Sensitivity: failed refits** (pre-registration deviation of 2026-12-13). Expanding-window
GARCH-t and GJR-t fits on GBP and JPY stop on the stationarity bound (integrated GARCH) in
over a third of refits, which the registered rule counts as failures and replaces with the
previous parameters. Accepting those boundary fits instead (exploratory):

{md_table(sensitivity_table(r), "{:d}")}

{verdict} With boundary fits accepted, the highest remaining failure share is
{worst["share"]:.1%} ({worst["model"]} on {worst["series"]}).
"""


def _exploratory(r: dict[str, pd.DataFrame]) -> str:
    x22 = r["dm"][r["dm"]["test"] == "X22-QLIKE"]
    mz = r["mz"]
    mz_ok = mz.groupby("horizon")["p_value"].apply(lambda p: float((p > ALPHA).mean()))
    roll = r["rolling10y"].pivot(index="series", columns="model", values="mean_qlike")
    exp = _qlike1(r)
    roll_better = int((roll[BENCH] < exp.loc[roll.index, BENCH]).sum())
    sub = r["subperiod"]
    era = sub[sub["split"] == "era"]
    rank_bench = (era.assign(rank=era.groupby(["series", "group"])["mean_qlike"].rank())
                  .query("model == @BENCH").groupby("group")["rank"].median())  # fmt: skip
    rho = r["rank_link"]["spearman_low_qlike_high_sharpe"]
    hv = r["vt_tests"][r["vt_tests"]["test"] == "X Harvey sharpe"]
    n22 = int(((x22["p_value"] < ALPHA) & (x22["mean_diff"] < 0)).sum())
    hv_pos = int((hv["diff"] > 0).sum())
    lines = [
        f"- 22-day QLIKE on non-overlapping blocks: {n22} of 128 comparisons beat {BENCH} at an "
        "uncorrected 5%.",
        "- Mincer-Zarnowitz: share of model and series pairs where (a, b) = (0, 1) is not "
        "rejected at 5%: "
        + ", ".join(f"{h} day{'s' if h > 1 else ''} {mz_ok.loc[h]:.0%}" for h in d.HORIZONS)
        + ".",
        f"- Ten-year rolling estimation gives {BENCH} a lower 1-day QLIKE than the expanding "
        f"window in {roll_better} of 16 series.",
        f"- Median rank of {BENCH} among the nine models by 1-day QLIKE: "
        + ", ".join(f"{g} {rank_bench.loc[g]:.0f}" for g in ("before 2008", "2008 on"))
        + ".",
        f"- Across the nine models, lower 1-day QLIKE goes with a higher net Sharpe (Spearman) "
        f"at a median of {rho.median():+.2f} over the 16 series.",
        f"- Harvey et al. design (EWMA, 20-day half-life, daily): median Sharpe change against "
        f"buy and hold {hv['diff'].median():+.2f}, positive in {hv_pos} of 16.",
    ]
    return "\n".join(lines)


def block(settings: Settings, folder: Path) -> str:
    r = _load(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    save_light_dark(lambda t: _dm_figure(r, t), settings.root / FIG_DM)
    save_light_dark(lambda t: _vt_figure(r, t), settings.root / FIG_VT)
    devs = deviation_checks(r)
    dev_text = ("None of the plan's deviation triggers (more than 5% failed refits, more than "
                "5% of days at the leverage cap) occurred." if not devs else
                "Deviation triggers that occurred (listed in the pre-registration's Deviations "
                "section): " + "; ".join(devs) + ".")  # fmt: skip
    return f"""
### Step 11.4: real data (pre-registered)

Plan: [pre-registration](docs/projects/pillar-11/PREREGISTRATION.md), tagged
`pillar11-preregistration` before any real-data statistic. Regenerate with
`uv run qrf study pillar11-real`. Data through {_through(settings)}; the results reproduce
with your own free FRED key and will move as new data arrives. Run from commit
`{str(manifest.get("git_commit", ""))[:7]}`.

Nine models forecast each series out of sample (expanding window, refit every 21 days, first
1,000 days for training). Confirmatory tests use QLIKE on 1-day forecasts.

{picture_md(FIG_DM, "mean QLIKE of each model relative to GARCH-N by series")}

**H1: is GARCH(1,1) among the best?**

{md_table(h1_table(r))}

**H2: who beats GARCH-N?** Diebold-Mariano, Holm across all 128 comparisons:

{md_table(h2_table(r))}

{_h_notes(r)}

**H4 and H5: vol targeting** with {TARGET_MODEL}, daily rebalancing, 1x costs (FX 1 bp;
Treasuries 0.25 bp of yield times duration):

{picture_md(FIG_VT, "Sharpe ratio and volatility of volatility, buy and hold against targeted")}

{md_table(vt_table(r))}

{_vt_notes(r)}

**Exploratory** (reported, never called confirmatory):

{_exploratory(r)}
{_sensitivity_text(r)}
{dev_text}
"""
