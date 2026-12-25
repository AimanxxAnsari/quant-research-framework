"""Pillar 9 real-data study: the README block and charts, built only from the saved tables.

Every number and every sentence of commentary below is computed from ``reports/pillar9/real``;
nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import md_table  # noqa: E402
from quant_research.studies.pillar9_real_data import ALPHA, PORTFOLIOS  # noqa: E402
from quant_research.studies.pillar9_real_run import BENCHMARK, METHODS  # noqa: E402

FIG_BREACH = "reports/pillar9/figures/real_breach_rates.png"
FIG_FZ0 = "reports/pillar9/figures/real_fz0.png"
MARKERS = ("o", "s", "D", "^", "v")


def _reg(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["run"] == "registered"]


def _order(df: pd.DataFrame) -> pd.DataFrame:
    rank = {p: i for i, p in enumerate(PORTFOLIOS)}
    out = df.assign(_r=df["portfolio"].map(rank)).sort_values("_r", kind="stable")
    return out.drop(columns="_r")


# ------------------------------------------------------------------ charts


def _breach_figure(cov: pd.DataFrame, t: Theme) -> plt.Figure:
    c = _order(_reg(cov))
    ports = list(dict.fromkeys(c["portfolio"]))
    ypos = {p: len(ports) - 1 - i for i, p in enumerate(ports)}
    fig, ax = plt.subplots(figsize=(9, 7.2))
    for k, m in enumerate(METHODS):
        rows = c[c["method"] == m]
        y = [ypos[p] + (k - 2) * 0.15 for p in rows["portfolio"]]
        rejected = rows["cc_p_holm"] < ALPHA
        ax.scatter(rows["rate"][~rejected], np.array(y)[~rejected], s=26, marker=MARKERS[k],
                   facecolors="none", linewidths=1.2, edgecolors=t.series[k], zorder=3)  # fmt: skip
        ax.scatter(rows["rate"][rejected], np.array(y)[rejected], s=26, marker=MARKERS[k],
                   color=t.series[k], label=m, zorder=3)  # fmt: skip
    ref_line(ax, x=0.01, label="1% expected", t=t)
    ax.set_yticks(list(ypos.values()), list(ypos.keys()))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("share of days with a loss beyond the 99% VaR")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               labelcolor=t.ink2, bbox_to_anchor=(0.5, -0.04))  # fmt: skip
    chart_title(
        ax,
        "99% VaR breach rates on real data",
        "Filled: conditional coverage rejected after Holm (H1); hollow: not rejected",
        t,
    )
    fig.tight_layout()
    return fig


def _fz0_figure(fz: pd.DataFrame, t: Theme) -> plt.Figure:
    f = _order(_reg(fz))
    ports = list(dict.fromkeys(f["portfolio"]))
    ypos = {p: len(ports) - 1 - i for i, p in enumerate(ports)}
    fig, ax = plt.subplots(figsize=(9, 7.2))
    for k, m in enumerate(METHODS[1:], start=1):
        rows = f[f["method"] == m]
        y = np.array([ypos[p] + (k - 2.5) * 0.17 for p in rows["portfolio"]])
        sig = (rows["p_value_holm"] < ALPHA).to_numpy()
        stat = rows["stat"].to_numpy()
        ax.scatter(stat[~sig], y[~sig], s=26, marker=MARKERS[k], facecolors="none", linewidths=1.2,
                   edgecolors=t.series[k], zorder=3)  # fmt: skip
        ax.scatter(stat[sig], y[sig], s=26, marker=MARKERS[k], color=t.series[k], label=m,
                   zorder=3)  # fmt: skip
    ref_line(ax, x=0.0, label="", t=t)
    ax.set_yticks(list(ypos.values()), list(ypos.keys()))
    ax.set_xlabel("Diebold-Mariano statistic on FZ0 loss against HS-250 (right = beats HS)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               labelcolor=t.ink2, bbox_to_anchor=(0.5, -0.04))  # fmt: skip
    chart_title(
        ax,
        "Do the GARCH methods beat historical simulation? (H4)",
        f"Filled: significant after Holm across the {len(f)} tests; hollow: not significant",
        t,
    )
    fig.tight_layout()
    return fig


def figures(root: Path, res: dict[str, pd.DataFrame]) -> None:
    save_light_dark(lambda t: _breach_figure(res["coverage"], t), root / FIG_BREACH)
    save_light_dark(lambda t: _fz0_figure(res["fz0"], t), root / FIG_FZ0)


# ------------------------------------------------------------------ tables


def _mark(p: float, holm: float) -> str:
    return "**" if holm < ALPHA else ("*" if p < ALPHA else "")


def summary_table(cov: pd.DataFrame, fz: pd.DataFrame) -> pd.DataFrame:
    c, f = _reg(cov), _reg(fz)
    rows = []
    for m in METHODS:
        x = c[c["method"] == m]
        y = f[f["method"] == m]
        sig = y[y["p_value_holm"] < ALPHA]
        rows.append({
            "Method": m,
            "Median breach rate": f"{x['rate'].median():.2%}",
            "H1 rejected": f"{int((x['cc_p_holm'] < ALPHA).sum())} of {len(x)}",
            "H2 rejected": f"{int((x['dq_p_holm'] < ALPHA).sum())} of {len(x)}",
            "H3 rejected": f"{int((x['z2_p_holm'] < ALPHA).sum())} of {len(x)}",
            "H4 beats HS": "benchmark" if m == BENCHMARK else
            f"{int((sig['mean_diff'] > 0).sum())} of {len(y)}",
            "H4 loses to HS": "" if m == BENCHMARK else f"{int((sig['mean_diff'] < 0).sum())}",
        })  # fmt: skip
    return pd.DataFrame(rows)


def portfolio_table(cov: pd.DataFrame, value: str, p: str, fmt: str) -> pd.DataFrame:
    c = _order(_reg(cov))
    out = {}
    for m in METHODS:
        x = c[c["method"] == m].set_index("portfolio")
        out[m] = [f"{format(v, fmt)}{_mark(a, b)}" for v, a, b in
                  zip(x[value], x[p], x[f"{p}_holm"], strict=True)]  # fmt: skip
        index = list(x.index)
    df = pd.DataFrame(out, index=index)
    days = c[c["method"] == METHODS[0]].set_index("portfolio")
    df.insert(0, "Days", [f"{int(v):,}" for v in days["days"]])
    df.insert(1, "From", list(days["first"]))
    return df.rename_axis("Portfolio").reset_index()


def fz0_table(fz: pd.DataFrame) -> pd.DataFrame:
    f = _order(_reg(fz))
    out = {}
    for m in METHODS[1:]:
        x = f[f["method"] == m].set_index("portfolio")
        out[m] = [f"{s:+.2f}{_mark(a, b)}" for s, a, b in
                  zip(x["stat"], x["p_value"], x["p_value_holm"], strict=True)]  # fmt: skip
        index = list(x.index)
    return pd.DataFrame(out, index=index).rename_axis("Portfolio").reset_index()


def runs_table(cov: pd.DataFrame, fz: pd.DataFrame) -> pd.DataFrame:
    """Registered against the two exploratory runs: refits failed and raw 5% rejections."""
    rows = []
    for run in ("registered", "boundary", "egarch"):
        c = cov[cov["run"] == run]
        if c.empty:
            continue
        g = c[c["method"].isin(METHODS[2:])]
        f = fz[(fz["run"] == run) & fz["method"].isin(METHODS[2:])]
        rows.append({
            "Run": run,
            "Failed refits (GARCH methods)": f"{g['failed_refits'].sum() / g['refits'].sum():.1%}",
            "H1 raw rejections": f"{int((g['cc_p'] < ALPHA).sum())} of {len(g)}",
            "H3 raw rejections": f"{int((g['z2_p'] < ALPHA).sum())} of {len(g)}",
            "Beats HS at raw 5%": f"{_count((f['p_value'] < ALPHA) & (f['mean_diff'] > 0))} of "
            f"{len(f)}",
        })  # fmt: skip
    return pd.DataFrame(rows)


def failed_table(cov: pd.DataFrame) -> pd.DataFrame:
    """Share of refits that failed, per portfolio: GARCH-t (FHS shares its fits) and
    GARCH-EVT (which also fails when the GPD tail cannot be fitted), for each run."""
    g = cov[cov["method"].isin(["GARCH-t", "GARCH-EVT"])].copy()
    g["share"] = g["failed_refits"] / g["refits"]
    g["col"] = g["method"] + ", " + g["run"]
    wide = g.pivot_table(index="portfolio", columns="col", values="share", aggfunc="first")
    cols = [f"{m}, {r}" for r in ("registered", "boundary", "egarch")
            for m in ("GARCH-t", "GARCH-EVT") if f"{m}, {r}" in wide.columns]  # fmt: skip
    wide = wide.reindex([p for p in PORTFOLIOS if p in wide.index])[cols]
    wide = wide[wide.max(axis=1) > 0]
    if wide.empty:
        return pd.DataFrame({"Portfolio": ["none"], "Failed refits": ["0%"]})
    return wide.map(lambda v: f"{v:.0%}").rename_axis("Portfolio").reset_index()


def traffic_table(tl: pd.DataFrame) -> pd.DataFrame:
    full = tl[tl["days"] >= 200]
    rows = []
    for m in METHODS:
        x = full[full["method"] == m]
        rows.append({"Method": m, "Portfolio-years": len(x),
                     "Yellow": int((x["zone"] == "yellow").sum()),
                     "Red": int((x["zone"] == "red").sum()),
                     "Red share": f"{(x['zone'] == 'red').mean():.1%}"})  # fmt: skip
    return pd.DataFrame(rows)


def split_table(sp: pd.DataFrame) -> pd.DataFrame:
    present = set(sp["period"])
    order = sorted(p for p in present if p.endswith("0s"))
    order += [p for p in ("before 2008", "from 2008") if p in present]
    piv = sp.pivot_table(index="period", columns="method", values="rate", aggfunc="median")
    n = sp[sp["method"] == METHODS[0]].groupby("period")["portfolio"].nunique()
    piv = piv.reindex(order)[list(METHODS)].map(lambda v: f"{v:.2%}")
    piv.insert(0, "Portfolios", n.reindex(order).astype(int))
    return piv.rename_axis("Period").reset_index()


def stress_table(st: pd.DataFrame) -> pd.DataFrame:
    s = st[st["portfolio"].isin(["Equal-risk book", "Trend book", "UST10Y", "EUR", "JPY"])]
    s = _order(s)
    out = pd.DataFrame({"Portfolio": s["portfolio"], "Window": s["window"],
                        "Loss": s["total_loss"].map(lambda v: f"{v:.1%}"),
                        "Worst day": s["worst_day"].map(lambda v: f"{v:.2%}"),
                        "Max drawdown": s["max_drawdown"].map(lambda v: f"{v:.1%}")})  # fmt: skip
    for m in METHODS:
        out[m] = s[f"breaches {m}"].astype(int).astype(str).to_numpy()
    out["Expected"] = (s["scored_days"] * 0.01).map(lambda v: f"{v:.1f}").to_numpy()
    return out


def ten_day_table(td: pd.DataFrame) -> pd.DataFrame:
    g = td.groupby(["method", "kind"], sort=False).agg(
        blocks=("blocks", "sum"), breaches=("breaches", "sum"),
        rejected=("kupiec_p", lambda p: int((p < ALPHA).sum())),
        portfolios=("portfolio", "nunique"), ratio=("ratio_to_rule", "median"))  # fmt: skip
    g = g.reset_index()
    return pd.DataFrame({"Method": g["method"], "10-day VaR": g["kind"],
                         "Blocks": g["blocks"].map(lambda v: f"{int(v):,}"),
                         "Breach rate": (g["breaches"] / g["blocks"]).map(lambda v: f"{v:.2%}"),
                         "Kupiec rejected (raw 5%)": [
                             f"{a} of {b}"
                             for a, b in zip(g["rejected"], g["portfolios"], strict=True)
                         ],
                         "Median VaR / rule": g["ratio"].map(lambda v: f"{v:.2f}")})  # fmt: skip


def corr_table(cr: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Pairs": cr["pairs"], "Number": cr["n_pairs"],
                        "Calm": cr["calm"].map(lambda v: f"{v:+.2f}"),
                        "Stress windows": cr["stressed"].map(lambda v: f"{v:+.2f}")})  # fmt: skip
    for q, name in (("0.05", "Both in lower 5%"), ("0.95", "Both in upper 5%")):
        col = f"exceed {q}"
        vals = cr[col] if col in cr else pd.Series(np.nan, index=cr.index)
        ns = cr[f"n {col}"] if f"n {col}" in cr else pd.Series(0, index=cr.index)
        out[name] = [f"{v:+.2f} ({int(n)} pairs)" if pd.notna(v) else "none with 30 days"
                     for v, n in zip(vals, ns, strict=True)]  # fmt: skip
    return out


def copula_table(cp: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"Copula": cp["copula"],
                         "nu": cp["nu"].map(lambda v: "" if pd.isna(v) else f"{v:.1f}"),
                         "AIC": cp["aic"].map(lambda v: f"{v:,.0f}"),
                         "P(all 16 below their 1% quantile)":
                             cp["joint_crash_all"].map(lambda v: f"{v:.2e}"),
                         "Book 99% VaR": cp["var99"].map(lambda v: f"{v:.3%}"),
                         "Book 97.5% ES": cp["es975"].map(lambda v: f"{v:.3%}")})  # fmt: skip


def curve_table(cs: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"Scenario": cs["scenario"], "Days": cs["days"],
                         "Loss": cs["loss"].map(lambda v: f"{v:+.2%}"),
                         "Distance (sd)": cs["distance"].map(lambda v: f"{v:.2f}"),
                         "Level share": cs["level_share"].map(lambda v: f"{v:.0%}")})  # fmt: skip


# ------------------------------------------------------------------ text


def _md(df: pd.DataFrame) -> str:
    """Markdown table with the first column as the row labels."""
    return md_table(df.set_index(df.columns[0]))


def _count(x: pd.Series) -> int:
    return int(x.sum())


def family_notes(cov: pd.DataFrame, fz: pd.DataFrame) -> str:
    """One computed sentence per confirmatory family, saying what was and was not significant."""
    c, f = _reg(cov), _reg(fz)
    f = f[f["method"] != BENCHMARK]
    n = c["portfolio"].nunique()
    lines = []
    names = {"cc_p": ("H1", "conditional coverage of 99% VaR"),
             "dq_p": ("H2", "dynamic quantile, simulated p-values"),
             "z2_p": ("H3", "Acerbi-Szekely Z2 for 97.5% ES")}  # fmt: skip
    for col, (fam, what) in names.items():
        rej = c[c[f"{col}_holm"] < ALPHA]
        by = rej.groupby("method").size().reindex(list(METHODS), fill_value=0)
        detail = ", ".join(f"{m} {n}" for m, n in by.items())
        clean = [str(m) for m, n in by.items() if n == 0]
        tail = f" No rejection for {', '.join(clean)}." if clean else ""
        lines.append(f"- **{fam}** ({what}): {len(rej)} of {len(c)} cells rejected after Holm "
                     f"({_count(c[col] < ALPHA)} at a raw 5%). By method, out of {n}: "
                     f"{detail}.{tail}")  # fmt: skip
    sig = f[f["p_value_holm"] < ALPHA]
    parts = []
    for m in METHODS[1:]:
        s = sig[sig["method"] == m]
        parts.append(f"{m} beats HS on {_count(s['mean_diff'] > 0)} and loses on "
                     f"{_count(s['mean_diff'] < 0)}")  # fmt: skip
    lines.append(f"- **H4** (FZ0 loss against HS-250): {len(sig)} of {len(f)} comparisons "
                 f"significant after Holm; {'; '.join(parts)} (out of {n} each). The other "
                 f"{len(f) - len(sig)} are not significant.")  # fmt: skip
    return "\n".join(lines)


def _expectation_notes(cov: pd.DataFrame, fz: pd.DataFrame) -> str:
    """Section 1's expectations held against the numbers (computed)."""
    c = _reg(cov)
    n = c["portfolio"].nunique()
    h1 = c.groupby("method")["cc_p_holm"].apply(lambda p: int((p < ALPHA).sum()))
    worst = h1.sort_values(ascending=False)
    garch = int(h1.reindex(list(METHODS[2:])).sum())
    simple = int(h1.reindex(list(METHODS[:2])).sum())
    f = _reg(fz)
    sig = f[(f["p_value_holm"] < ALPHA) & f["method"].isin(METHODS[2:])]
    wins = _count(sig["mean_diff"] > 0)
    return (f"Section 1 expected HS and EWMA normal to fail coverage most often. They have "
            f"{simple} H1 rejections between them against {garch} for the three GARCH methods "
            f"together; the most rejected method is {worst.index[0]} "
            f"({int(worst.iloc[0])} of {n}). "
            f"It expected the GARCH methods to beat HS on FZ0 for most portfolios: they do so "
            f"significantly in {wins} of {3 * n} comparisons.")  # fmt: skip


def block_real(folder: Path, root: Path) -> str:
    """The real-data part of the README section."""
    res = {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))}
    man = json.loads((folder / "manifest.json").read_text())
    cov, fz = res["coverage"], res["fz0"]
    c = _reg(cov)
    n = c["portfolio"].nunique()
    n_h4 = int((_reg(fz)["method"] != BENCHMARK).sum())
    fig1 = picture_md(FIG_BREACH, "99% VaR breach rates by portfolio and method")
    fig2 = picture_md(FIG_FZ0, "Diebold-Mariano statistics on FZ0 loss against HS")
    return rf"""### Real data: five VaR and ES methods on 16 series and two books (step 9.5)

Run once, as pre-registered in [the pre-registration](docs/projects/pillar-9/PREREGISTRATION.md)
(tag `pillar9-preregistration`), from commit `{str(man.get("git_commit", ""))[:7]}` on data
through **{man["data_through"]}**. Live FRED data: the numbers reproduce with your own free key
and will move as new data arrives. 99% VaR and 97.5% VaR and ES, one day ahead, first forecast
after 1,000 returns, GARCH refits every 21 days on an expanding window. Evaluation samples run
from {int(c["days"].min()):,} to {int(c["days"].max()):,} days per portfolio. Daily forecasts are
kept, dated, in the data folder; they are not committed.

{_md(summary_table(cov, fz))}

{family_notes(cov, fz)}

{_expectation_notes(cov, fz)}

{fig1}

Breach rates (99% VaR). `**` rejected by H1 after Holm, `*` rejected at a raw 5% only.

{_md(portfolio_table(cov, "rate", "cc_p", ".2%"))}

Acerbi-Szekely Z2 for 97.5% ES (0 when right, negative when risk is too low; H3 markers as above).

{_md(portfolio_table(cov, "z2", "z2_p", "+.3f"))}

{fig2}

Diebold-Mariano statistics on FZ0 loss against HS-250 (positive: the method scores better;
`**` significant after Holm across the {n_h4} tests, `*` at a raw 5% only).

{_md(fz0_table(fz))}

#### Exploratory (section 6; no family-wise claims)

Share of refits that failed and kept the previous fit (GARCH-t, whose fits FHS shares, and
GARCH-EVT, which also fails when the GPD tail cannot be fitted), where any did:

{_md(failed_table(cov))}

The registered run against the boundary-fit run and EGARCH-t in place of GARCH-t (GARCH-t, FHS
and GARCH-EVT only; raw 5% counts):

{_md(runs_table(cov, fz))}

Basel traffic light, calendar years with at least 200 scored days, all {n} portfolios:

{_md(traffic_table(res["traffic_light"]))}

Median breach rate across portfolios by period:

{_md(split_table(res["splits"]))}

Stress windows for the two books and three single series (losses positive; breaches of each
method's 99% VaR inside the window against the 1% expected):

{_md(stress_table(res["stress_windows"]))}

Ten-day risk on non-overlapping blocks, all portfolios pooled: square-root-of-time against the
10-day VaR simulated forward from each GARCH method's own fit:

{_md(ten_day_table(res["ten_day"]))}

Correlation of the 16 series, calm days against the stress windows, and Longin-Solnik
exceedance correlations (pairs with at least 30 joint exceedances):

{_md(corr_table(res["correlation"]))}

Copulas on the GARCH-t residuals of the 16 series, and the equal-risk book's one-day risk with
FHS margins:

{_md(copula_table(res["copula"]))}

Curve shocks and reverse stress for an equal-risk book of the seven par bonds (losses as a share
of book value):

{_md(curve_table(res["curve_stress"]))}
"""
