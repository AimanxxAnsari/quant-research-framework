"""README text and charts for the Pillar 10 real-data study, built only from the files that
``pillar10-real`` saved (no hand-typed numbers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.reporting import cell, md_table  # noqa: E402
from quant_research.studies import pillar10_real_run as rr  # noqa: E402

FIG_WEALTH = "reports/pillar10/figures/real_wealth.png"
FIG_SHARPE = "reports/pillar10/figures/real_sharpe.png"
FIG_CURVE = "reports/pillar10/figures/real_curve_factors.png"


def real_dir(root: Path) -> Path:
    return root / "reports" / "pillar10" / "real"


def load(root: Path) -> dict[str, Any]:
    f = real_dir(root)
    csv = {p.stem: pd.read_csv(p, index_col=0) for p in sorted(f.glob("*.csv"))}
    js = {p.stem: json.loads(p.read_text()) for p in sorted(f.glob("*.json"))}
    return {**csv, **js}


# ------------------------------------------------------------------ charts


def _colours(methods: list[str], t: Theme) -> dict[str, str]:
    return {m: t.ink if m == rr.BENCHMARK else t.series[(i - 1) % len(t.series)]
            for i, m in enumerate(methods)}  # fmt: skip


def _wealth_figure(monthly: pd.DataFrame, t: Theme) -> plt.Figure:
    m = rr.common(monthly)
    m.index = pd.DatetimeIndex(m.index)
    wealth = (1.0 + m).cumprod().apply(np.log)
    colours = _colours(list(m.columns), t)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for c in m.columns:
        ax.plot(wealth.index, wealth[c], color=colours[c], lw=2.0 if c == rr.BENCHMARK else 1.4,
                ls="--" if c == rr.BENCHMARK else "-", label=c)  # fmt: skip
    ax.set_ylabel("log of cumulative net excess return")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=8.5,
              labelcolor=t.ink2, frameon=False)  # fmt: skip
    ax.set_title("Net excess return of each allocation method, 1x costs", loc="left", pad=22,
                 color=t.ink)  # fmt: skip
    ax.text(0, 1.02, "Common months only; rebalanced monthly from the last 60 months",
            transform=ax.transAxes, fontsize=9, color=t.ink2)  # fmt: skip
    fig.tight_layout()
    return fig


def _sharpe_figure(desc: pd.DataFrame, t: Theme) -> plt.Figure:
    methods = list(desc.index)
    ys = np.arange(len(methods))[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    marks = {"sharpe": ("o", t.series[0], "full history"),
             "sharpe to 2008": ("s", t.series[1], "to 2008"),
             "sharpe from 2009": ("D", t.series[2], "from 2009")}  # fmt: skip
    for col, (mk, colour, label) in marks.items():
        ax.plot(desc[col], ys, mk, color=colour, ms=7 if col == "sharpe" else 5, label=label,
                ls="none")  # fmt: skip
    ref_line(ax, x=cell(desc, rr.BENCHMARK, "sharpe"), label="1/N", t=t)
    ax.set_yticks(ys, methods)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("annualised net Sharpe ratio")
    ax.set_ylim(-0.6, len(methods) - 0.1)  # headroom so the 1/N label clears the top row
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.5,
              labelcolor=t.ink2, frameon=False)  # fmt: skip
    ax.set_title("Net Sharpe ratio by method and period", loc="left", pad=10, color=t.ink)
    fig.tight_layout()
    return fig


def _curve_figure(ns: pd.DataFrame, rmse: pd.DataFrame, t: Theme) -> plt.Figure:
    ns = ns.copy()
    ns.index = pd.DatetimeIndex(ns.index)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [2, 1]})
    for i, c in enumerate(ns.columns):
        a1.plot(ns.index, ns[c], color=t.series[i], lw=1.4, label=c)
    a1.axhline(0.0, color=t.ink2, lw=0.8)
    a1.set_ylabel("Nelson-Siegel beta, percent")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5,
              labelcolor=t.ink2, frameon=False)  # fmt: skip
    a1.set_title("Par curve factors (month end)", loc="left", fontsize=10.5, pad=8)
    a2.bar(rmse.index, rmse["median_bp"], color=t.series[0], width=0.8)
    a2.set_ylabel("median daily RMSE, bp")
    a2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    a2.set_title("Svensson fit error by year", loc="left", fontsize=10.5, pad=8)
    fig.suptitle("Treasury par curve, descriptive", x=0.01, ha="left", fontsize=12.5,
                 fontweight="bold", color=t.ink)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def figures(root: Path, r: dict[str, Any]) -> None:
    save_light_dark(lambda t: _wealth_figure(r["monthly_x1"], t), root / FIG_WEALTH)
    save_light_dark(lambda t: _sharpe_figure(r["describe"], t), root / FIG_SHARPE)
    save_light_dark(
        lambda t: _curve_figure(r["ns_factors_month_end"], r["svensson_rmse_by_year"], t),
        root / FIG_CURVE,
    )


# ------------------------------------------------------------------ text


def _h1_notes(h1: pd.DataFrame, h23: dict[str, Any]) -> list[str]:
    beats = list(h1.index[h1["verdict"] == "beats 1/N"])
    loses = list(h1.index[h1["verdict"] == "loses to 1/N"])
    raw = list(h1.index[h1["p_value"] < 0.05])
    lines = [
        "- **H1.** "
        + (f"{len(beats)} of {len(h1)} methods beat 1/N after Holm ({', '.join(beats)}). "
           if beats else f"None of the {len(h1)} methods beats 1/N after Holm. ")
        + (f"{', '.join(loses)} lose{'s' if len(loses) == 1 else ''} to it. " if loses else "")
        + (f"Before the adjustment {len(raw)} had p below 0.05 ({', '.join(raw)})."
           if raw else "No unadjusted p-value is below 0.05."),
        f"- **H2.** The best method on the full history is {h23['best']} (net Sharpe "
        f"{h23['best_sharpe_annual']:.2f}). Counting {h23['n_trials_effective']:.1f} effective "
        f"trials, its deflated Sharpe ratio is {h23['dsr']:.2f}, "
        + ("above 0.95, so it counts as significant: its Sharpe ratio is above zero even "
           "after allowing for the trials. That says nothing about beating 1/N, which is "
           "what H1 tests."
           if h23["dsr"] > 0.95 else "not above 0.95, so it is not significant."),
        f"- **H3.** The probability of backtest overfitting from picking the in-sample best of "
        f"the eight is {h23['pbo']:.2f}.",
    ]  # fmt: skip
    return lines


def _expectations(h1: pd.DataFrame, pos: pd.DataFrame) -> list[str]:
    diffs = ", ".join(f"{m} {cell(h1, m, 'difference'):+.2f} ({h1.loc[m, 'verdict']!s})"
                      for m in ("min variance (sample)", "HRP"))  # fmt: skip
    mv2 = cell(pos, "min variance (sample)", "2Y weight")
    smv_turn = cell(pos, "shrunk mean-variance", "turnover a year")
    top_turn = str(pos["turnover a year"].idxmax())
    return [
        "- Expected in advance: minimum variance and HRP beat 1/N. Their Sharpe differences "
        f"against 1/N are {diffs}.",
        f"- Expected: minimum variance concentrates in the 2-year index. Its average "
        f"2-year weight is {mv2:.0%}.",
        f"- Expected: shrunk mean-variance trades most. It trades {smv_turn:.1f} times NAV a "
        f"year; the most active method is {top_turn} "
        f"({cell(pos, top_turn, 'turnover a year'):.1f} times).",
    ]


def _fmt_h1(h1: pd.DataFrame) -> str:
    t = h1[["sharpe_method", "sharpe_1n", "difference", "p_value", "p_holm", "verdict"]]
    t = t.rename(columns={"sharpe_method": "Sharpe", "sharpe_1n": "1/N Sharpe",
                          "p_value": "p", "p_holm": "p (Holm)"})  # fmt: skip
    return md_table(t, {"Sharpe": "{:.2f}", "1/N Sharpe": "{:.2f}", "difference": "{:+.2f}",
                        "p": "{:.3f}", "p (Holm)": "{:.3f}"})  # fmt: skip


def _fmt_alongside(desc: pd.DataFrame, pos: pd.DataFrame, costs: pd.DataFrame) -> str:
    a = desc[["sharpe", "vol_ann", "max_drawdown", "sharpe to 2008", "sharpe from 2009"]]
    a = a.join(pos[["turnover a year", "assets held", "max weight", "bond weight",
                    "bond risk share"]])  # fmt: skip
    fa = {"sharpe": "{:.2f}", "vol_ann": "{:.1%}", "max_drawdown": "{:.1%}",
          "sharpe to 2008": "{:.2f}", "sharpe from 2009": "{:.2f}", "turnover a year": "{:.2f}",
          "assets held": "{:.1f}", "max weight": "{:.0%}", "bond weight": "{:.0%}",
          "bond risk share": "{:.0%}"}  # fmt: skip
    return (
        md_table(a, fa) + "\n\n**Net Sharpe by cost level** (one-way costs: FX 1 bp, "
        "Treasuries 2 bp at 1x):\n\n" + md_table(costs, "{:.2f}")
    )


def _fmt_sens(sens: pd.DataFrame, gross: pd.DataFrame) -> str:
    t = sens[["variant", "sharpe", "difference", "p_value", "months"]].copy()
    t["months"] = t["months"].astype(int).astype(str)
    # 1/N is the reference in each variant: no difference or p-value of its own
    t["difference"] = [("" if np.isnan(v) else f"{v:+.2f}") for v in t["difference"]]
    t["p_value"] = [("" if np.isnan(v) else f"{v:.3f}") for v in t["p_value"]]
    note = ", ".join(f"{k} {v:.1f}x" for k, v in gross["max gross"].items() if k != rr.BENCHMARK)
    parts = []
    for variant, g in sens.groupby("variant", sort=False):
        d = g["difference"].dropna()
        parts.append(
            f"{variant}, {int((d > 0).sum())} of {len(d)} above 1/N and "
            f"{int((g['p_value'] < 0.05).sum())} with unadjusted p below 0.05"
        )
    return (md_table(t, {"sharpe": "{:.2f}"})
            + "\n\nBy variant: " + "; ".join(parts) + ". Largest gross exposure of the "
            f"unconstrained methods: {note}.")  # fmt: skip


def _quotes(n: int) -> str:
    return "1 quote" if n == 1 else f"{n} quotes"


def _descriptive(r: dict[str, Any]) -> str:
    meta = r["meta"]["descriptive"]
    pca = r["curve_pca"].loc["explained"]
    rmse = r["svensson_rmse_by_year"]
    worst = int(rmse["median_bp"].idxmax())
    worst_bp = float(rmse.loc[worst, "median_bp"])
    sr = r["short_rates"]
    srm = meta["short_rate"]
    ex = r["exposures"]
    cols = [c for c in ex.columns if not c.startswith("t_") and c not in ("r2", "months")]
    tab = ex[cols].copy()
    for c in cols:
        tab[c] = [f"{v:.3f} ({tv:+.1f})" for v, tv in zip(ex[c], ex[f"t_{c}"], strict=True)]
    tab["R2"] = ex["r2"].map("{:.2f}".format)
    srt = sr[["kappa", "kappa_se", "theta", "theta_se", "sigma", "sigma_se", "half_life_years"]]
    return f"""**Curve models** (Treasury par curve, {meta["curve_first"]} to {meta["curve_last"]},
{meta["curve_days"]} days with every tenor from 3 months to 20 years; {meta["curve_dropped_days"]}
days dropped for a missing tenor). Daily Svensson fits to par yields failed to converge on
{meta["svensson_failed_days"]} days. The median fit error over all years is
{rmse["median_bp"].median():.1f} bp (worst year {worst}: {worst_bp:.1f} bp).
The first three principal components of daily changes explain {pca["PC1"]:.1%},
{pca["PC2"]:.1%} and {pca["PC3"]:.1%} of the variance. The comparison with the Federal Reserve's
GSW curve was skipped: there is no GSW collector in the warehouse.

{picture_md(FIG_CURVE, "Nelson-Siegel factor paths and Svensson fit error by year")}

**Short rates** (monthly 3-month Treasury yield, {srm["first"]} to {srm["last"]},
{srm["months"]} months; {_quotes(int(srm["floored_months"]))} of 0.00% floored at 0.005% for CIR
only).
Standard errors from the observed information. Rates are decimals per year. These describe the
series; they are not pricing models.

{md_table(srt, "{:.4f}")}

CIR {"meets" if cell(sr, "CIR", "feller") > 0.5 else "breaks"} the Feller condition. Log
likelihoods: Vasicek {srm["loglik_vasicek"]:.1f}, CIR {srm["loglik_cir"]:.1f} (CIR on the
floored series).

**Factor exposures** (monthly; betas with Newey-West t-statistics in brackets; curve factors are
changes in percentage points, FX factors are log excess returns). Descriptive only:

{md_table(tab, "{}")}
"""


def block(root: Path) -> str:
    r = load(root)
    figures(root, r)
    h1, h23, meta = r["h1"], r["h2_h3"], r["meta"]
    fails = sum(len(v) for v in r["failures"].values())
    frozen = r["holdout_frozen"]
    lines = "\n".join([*_h1_notes(h1, h23), *_expectations(h1, r["positions"])])
    return f"""
### Step 10.6: which allocation method survives on real data?

Pre-registered in [the Pillar 10 pre-registration](docs/projects/pillar-10/PREREGISTRATION.md)
(tag `pillar10-preregistration`) before any number below existed. Regenerate with
`uv run qrf study pillar10-real` (your own free FRED key; live data, so the numbers move as new
data arrives). Data through {meta["data_through"]}. Eight long-only methods on nine currencies
and seven Treasury par-bond indices, monthly, each estimated from the last 60 monthly excess
returns, filled the next day through the Pillar 4 engine with Pillar 7 costs. Tests use the
{h23["months"]} months from {h23["first_month"]} to {h23["last_month"]} on which every method
held positions. Optimiser or Cholesky failures (previous weights kept): {fails}.

These series were used before by Pillars 2, 4, 6, 7 and 11 (pre-registration section 2), so
this is not a fresh test of the past. The clean test is the forward holdout: decisions from
{frozen["first_decision_on_or_after"]}, opened once, not before {frozen["not_before"]}.

{picture_md(FIG_WEALTH, "cumulative net excess return of the eight methods")}

**H1: net Sharpe ratio against 1/N** (annualised; Ledoit-Wolf 2008 test, two-sided, Holm
across the 7 methods):

{_fmt_h1(h1)}

{lines}

{picture_md(FIG_SHARPE, "net Sharpe ratio by method, full history and before and after 2008")}

**Reported alongside** (no decision rests on these; turnover is traded notional per year as a
multiple of NAV, drift trades included; weights are averages over decisions; bond risk share
uses each window's sample covariance):

{_fmt_alongside(r["describe"], r["positions"], r["costs"])}

**Exploratory sensitivities** (not pre-registered tests; unadjusted p-values against 1/N in
the same variant):

{_fmt_sens(r["sensitivities"], r["unconstrained_gross"])}

{_descriptive(r)}"""
