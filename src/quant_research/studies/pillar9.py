"""Pillar 9: risk engine (VaR, ES, backtests, copulas, stress).

    uv run qrf study pillar9

Step 9.2 measures the size and power of the backtests on simulated data
(``pillar9_backtests``); step 9.3 covers horizon scaling, copula joint crashes and curve
stress (``pillar9_portfolio``). The real-data study (step 9.5) is ``qrf study pillar9-real``;
when its tables exist, ``compose`` puts its block first.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import NullLocator, PercentFormatter  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402
from quant_research.studies import pillar9_backtests as bk  # noqa: E402
from quant_research.studies import pillar9_portfolio as pf  # noqa: E402

OUT = Path("reports") / "pillar9"
FIG_POWER = "reports/pillar9/figures/backtest_power.png"
FIG_HORIZON = "reports/pillar9/figures/sqrt_time.png"
FIG_COPULA = "reports/pillar9/figures/joint_crash.png"
REPS = 2000
FZ0_REPS = 2000
DQ_REPS = 1000
DQ_SIMS = 1000
PANEL_DAYS = (250, 1000)
MARKERS = ("o", "s", "D", "^", "v")


def _power_figure(sp: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    ypos = {test: i for i, test in enumerate(reversed(bk.TESTS))}
    for ax, days in zip(axes, PANEL_DAYS, strict=True):
        d = sp[sp["days"] == days]
        for k, name in enumerate(bk.FORECASTS):
            rows = d[d["forecast"] == name]
            y = [ypos[x] + (k - 2) * 0.13 for x in rows["test"]]
            ax.scatter(rows["reject"], y, s=30, marker=MARKERS[k], color=t.series[k],
                       label=name, zorder=3)  # fmt: skip
        ref_line(ax, x=bk.ALPHA, label="5%", t=t)
        ax.set_xlim(-0.02, 1.02)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"share of samples rejected at 5%, {days} days")
    axes[0].set_yticks(list(ypos.values()), list(ypos.keys()))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               labelcolor=t.ink2, bbox_to_anchor=(0.5, -0.08))  # fmt: skip
    sub = "Oracle rejections are false alarms (size); the others are wrong forecasts (power)"
    chart_title(axes[0], "How often each backtest rejects", sub, t)
    fig.tight_layout()
    return fig


def _reject_table(sp: pd.DataFrame, days: int) -> pd.DataFrame:
    d = sp[sp["days"] == days].pivot(index="forecast", columns="test", values="reject")
    out = d.loc[list(bk.FORECASTS), list(bk.TESTS)]
    out.index.name = "forecast"
    return out


def _fz0_table(fz: pd.DataFrame) -> pd.DataFrame:
    rows: dict[str, dict[str, float]] = {}
    power = fz[~fz["comparison"].str.endswith("(size)")]
    for comp, d in power.groupby("comparison", sort=False):
        for _, r in d.iterrows():
            days = int(r["days"])
            rows.setdefault(str(comp), {})[f"favours oracle, {days:,}d"] = r["right"]
            rows[str(comp)][f"favours the other, {days:,}d"] = r["wrong"]
    out = pd.DataFrame(rows).T
    out.index.name = "comparison"
    return out


def _notes(sp: pd.DataFrame, fz: pd.DataFrame) -> str:
    def rej(f: str, test: str, days: int) -> float:
        row = sp[(sp["forecast"] == f) & (sp["test"] == test) & (sp["days"] == days)]
        return float(row["reject"].iloc[0])

    o, nrm, low, hs = bk.FORECASTS[0], bk.FORECASTS[1], bk.FORECASTS[2], bk.FORECASTS[4]
    size = sp[(sp["forecast"] == o) & (sp["test"] != "Traffic light not green")]
    big = sp["days"].max()
    fz_size = fz[fz["comparison"].str.endswith("(size)")].set_index("days")["wrong"]
    fz_norm = fz[fz["comparison"] == f"Oracle vs {nrm}"].set_index("days")["right"]

    def size_range(test: str) -> str:
        v = size[size["test"] == test]["reject"]
        return f"{test} ({v.min():.1%} to {v.max():.1%})"

    by_test = size.groupby("test")["reject"]
    over = [size_range(x) for x in bk.TESTS if x in by_test.groups and by_test.min()[x] > 0.075]
    under = [size_range(x) for x in bk.TESTS if x in by_test.groups and by_test.max()[x] < 0.025]
    lines = [
        f"- Size: on the oracle, the five formal tests reject {size['reject'].min():.1%} to "
        f"{size['reject'].max():.1%} of samples at a nominal 5% across "
        f"{', '.join(f'{d:,}' for d in bk.LENGTHS)} days. Above 7.5% at every length "
        f"(chi-square critical values): {', '.join(over) or 'none'}. Below 2.5% at every "
        f"length: {', '.join(under) or 'none'}. The traffic light is not a 5% test: it flags "
        f"{rej(o, 'Traffic light not green', 250):.1%} of correct one-year samples.",
        f"- Tails that are too thin: Kupiec rejects the normal forecast with the true "
        f"volatility in {rej(nrm, 'Kupiec', 250):.0%} of one-year samples (the oracle: "
        f"{rej(o, 'Kupiec', 250):.0%}) "
        f"and {rej(nrm, 'Kupiec', big):.0%} of {big:,}-day samples.",
        f"- Risk that is 20% too low: Kupiec rejects it in "
        f"{rej(low, 'Kupiec', 250):.0%} of one-year samples and Z2 in "
        f"{rej(low, 'Acerbi-Szekely Z2', 250):.0%}.",
        f"- Historical simulation at 1,000 days: DQ, which also looks at clustering, "
        f"rejects it in {rej(hs, 'Dynamic quantile', 1000):.0%} of samples and Kupiec in "
        f"{rej(hs, 'Kupiec', 1000):.0%}.",
        f"- FZ0 comparison: with two equally good forecasts the Diebold-Mariano test rejects "
        f"{', '.join(f'{v:.1%} at {d:,} days' for d, v in fz_size.items())}. It prefers the "
        f"oracle to the normal forecast with the true volatility in "
        f"{', '.join(f'{v:.0%} of samples at {d:,} days' for d, v in fz_norm.items())}.",
    ]
    return "\n".join(lines)


def block(sp: pd.DataFrame, fz: pd.DataFrame) -> str:
    reps = REPS
    pct = "{:.1%}"
    return f"""
### Step 9.2: how much can a backtest tell? (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar9`. Every number
below is computed by that command. Each market is a GARCH(1,1) with unit-variance t(6) shocks,
so the true volatility of every day is known and nothing is estimated. The oracle forecast
uses it; four alternatives are wrong in known ways. {reps:,} markets per sample length.

Breaches $I_t = \\mathbf{{1}}[r_t < -\\mathrm{{VaR}}_t]$ at 99%. Expected shortfall at 97.5% is
tested with Acerbi and Szekely's

$$Z_2 = \\sum_{{t=1}}^{{T}} \\frac{{r_t I_t}}{{T\\,(1-a)\\,\\mathrm{{ES}}_t}} + 1,$$

which is zero on average when VaR and ES are right and negative when risk is too low. Its
critical values are simulated under each forecast's own predictive law.

{picture_md(FIG_POWER, "rejection rate of each backtest for each forecast at 250 and 1000 days")}

**Share of samples rejected at 5%, 250 days** (traffic light: share not green):

{md_table(_reject_table(sp, 250), pct)}

**1,000 days:**

{md_table(_reject_table(sp, 1000), pct)}

**2,500 days:**

{md_table(_reject_table(sp, 2500), pct)}

**FZ0 comparative backtest** (Diebold-Mariano on the Fissler-Ziegel FZ0 loss of 97.5% VaR and
ES, 5% two-sided; {FZ0_REPS:,} markets):

{md_table(_fz0_table(fz), pct)}

{_notes(sp, fz)}
"""


def dq_block(dq: pd.DataFrame) -> str:
    """Size and power of DQ with simulated critical values (coded for step 9.5)."""
    wide = dq.pivot_table(index=["forecast", "critical_values"], columns="days", values="reject")
    wide = wide.reindex(list(bk.FORECASTS), level=0)
    wide.columns = [f"{c:,} days" for c in wide.columns]
    table = wide.reset_index().rename(columns={"forecast": "Forecast",
                                               "critical_values": "Critical values"})  # fmt: skip
    o = dq[dq["forecast"] == bk.FORECASTS[0]]
    sim = o[o["critical_values"] == "simulated"]["reject"]
    chi = o[o["critical_values"] == "chi-square"]["reject"]
    return f"""
**DQ with simulated critical values** (registered for H2 and checked here before any real
data): iid Bernoulli(1%) hit sequences regressed on the forecast's own VaR path, {DQ_SIMS:,}
draws per sample and {DQ_REPS:,} markets. On the oracle it rejects {sim.min():.1%} to
{sim.max():.1%} of samples at a nominal 5%, against {chi.min():.1%} to {chi.max():.1%} with
chi-square critical values.

{md_table(table, "{:.1%}")}
"""


# ------------------------------------------------------------------ step 9.3


def _horizon_figure(hz: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, (shocks, d) in enumerate(hz.groupby("shocks", sort=False)):
        c = t.series[k]
        ax.plot(d["start"], d["var_ratio"], "-", marker="o", ms=4, color=c,
                label=f"99% VaR, {shocks} shocks")  # fmt: skip
        ax.plot(d["start"], d["es_ratio"], "--", color=c, lw=1.4,
                label=f"97.5% ES, {shocks} shocks")  # fmt: skip
    ref_line(ax, y=1.0, t=t)
    ax.text(0.26, 0.997, "rule exact", va="top", ha="left", fontsize=8.5, color=t.ink2)
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [f"{x:g}x" for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="starting variance as a multiple of the long-run variance",
           ylabel=f"true {pf.H}-day risk / (sqrt({pf.H}) x 1-day risk)")  # fmt: skip
    ax.legend(loc="upper right", ncol=2, labelcolor=t.ink2, fontsize=8.5)
    sub = "Above 1: the square-root-of-time rule understates risk; below 1: it overstates it"
    chart_title(ax, f"Scaling 1-day risk to {pf.H} days under GARCH(1,1)", sub, t)
    fig.tight_layout()
    return fig


def _copula_figure(cp: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, (name, d) in enumerate(cp.groupby("copula", sort=False)):
        ax.plot(d["rho"], d["joint_crash"], "-", marker="o", ms=4, color=t.series[k],
                label=f"{name} copula")  # fmt: skip
    ax.set_yscale("log")
    ax.set(xlabel="pairwise correlation of the four assets",
           ylabel="probability per day")  # fmt: skip
    ax.legend(loc="lower right", labelcolor=t.ink2, fontsize=8.5)
    sub = "All four assets below their own 1% quantile on the same day; same margins"
    chart_title(ax, "Joint crashes: Gaussian against t copula", sub, t)
    fig.tight_layout()
    return fig


def _copula_table(cp: pd.DataFrame) -> pd.DataFrame:
    g = cp[cp["copula"] == "Gaussian"].set_index("rho")
    tc = cp[cp["copula"] != "Gaussian"].set_index("rho")
    out = pd.DataFrame(
        {
            "joint crash, Gaussian": g["joint_crash"],
            "joint crash, t": tc["joint_crash"],
            "VaR99, Gaussian (%)": 100 * g["var99"],
            "VaR99, t (%)": 100 * tc["var99"],
            "ES97.5, Gaussian (%)": 100 * g["es975"],
            "ES97.5, t (%)": 100 * tc["es975"],
        }
    )
    out.index = [f"{r:.1f}" for r in out.index]
    out.index.name = "correlation"
    return out


def _stress_table(st: pd.DataFrame) -> pd.DataFrame:
    out = st.copy()
    out["loss (bp of book)"] = 1e4 * out["loss"]
    out = out[["scenario", "days", "loss (bp of book)", "distance", "level_share"]]
    out = out.rename(columns={"distance": "Mahalanobis distance",
                              "level_share": "share along the level factor"})  # fmt: skip
    out["days"] = out["days"].astype(int).astype(str)
    return out.set_index("scenario")


def _notes_93(hz: pd.DataFrame, cp: pd.DataFrame, st: pd.DataFrame) -> str:
    def ratio(shocks: str, which: str) -> tuple[float, float]:
        d = hz[hz["shocks"] == shocks].sort_values("start")
        return float(d[which].iloc[0]), float(d[which].iloc[-1])

    n_lo, n_hi = ratio("normal", "var_ratio")
    t_lo, t_hi = ratio("t(6)", "var_ratio")
    mid = cp[cp["rho"] == 0.5].set_index("copula")
    g, tc = mid.loc["Gaussian"], mid.drop("Gaussian").iloc[0]
    p = cp["joint_crash"]
    se = (p * (1 - p) / pf.COPULA_SIMS) ** 0.5
    mc_gap = float(((cp["joint_crash_mc"] - p) / se).abs().max())
    one = st[st["days"] == 1]
    rev = one[one["scenario"].str.startswith("reverse")].iloc[0]
    rev_loss, rev_share = float(rev["loss"]), float(rev["level_share"])
    lvl_loss = float(one[one["scenario"].str.startswith("level +")]["loss"].iloc[0])
    return "\n".join([
        f"- Square-root-of-time, 99% VaR: from a quarter of the long-run variance the true "
        f"{pf.H}-day VaR is {n_lo:.2f} times the scaled 1-day number with normal shocks and "
        f"{t_lo:.2f} with t(6) shocks; from four times the long-run variance it is {n_hi:.2f} "
        f"and {t_hi:.2f}.",
        f"- Joint crashes at correlation 0.5: all four assets fall below their 1% quantile "
        f"together on {g['joint_crash']:.3%} of days under the Gaussian copula and "
        f"{tc['joint_crash']:.3%} under the t copula ({tc['joint_crash'] / g['joint_crash']:.1f} "
        f"times as often). The equal-weight book's 99% VaR: {100 * g['var99']:.2f}% against "
        f"{100 * tc['var99']:.2f}%. The simulated joint-crash counts are within "
        f"{mc_gap:.1f} binomial standard errors of the CDF values.",
        f"- Curve stress: the worst scenario inside the 99% plausibility region loses "
        f"{1e4 * rev_loss:.1f} bp in a day against {1e4 * lvl_loss:.1f} bp "
        f"for a 3 sd level shock; {rev_share:.1%} of the scenario lies along "
        "the level factor.",
    ])  # fmt: skip


def block_93(hz: pd.DataFrame, cp: pd.DataFrame, st: pd.DataFrame) -> str:
    return rf"""
### Step 9.3: horizons, joint crashes and curve stress (simulation)

Same rules: simulated markets, fixed seeds, every number generated by `qrf study pillar9`.

**Square-root-of-time.** Basel's old rule scales 1-day VaR by $\sqrt{{h}}$, which is exact only
for independent normal returns. Under GARCH(1,1) ($\alpha = 0.08$, $\beta = 0.90$) the true
{pf.H}-day risk is simulated forward from different starting volatilities. Its variance
follows the closed form

$$\mathrm{{Var}}_t\Big(\sum_{{k=1}}^{{h}} r_{{t+k}}\Big)
= h\bar v + (\sigma_{{t+1}}^2 - \bar v)\,\frac{{1 - p^h}}{{1 - p}},$$

but the quantile also depends on how the shocks' tails add up and on volatility that is itself
random.

{picture_md(FIG_HORIZON, "ratio of true 10-day risk to the square-root-of-time scaled 1-day risk")}

**Joint crashes.** Four assets with identical t(5) margins and the same pairwise correlation,
joined by a Gaussian or a t({pf.COPULA_NU:g}) copula, held in an equal-weight book.
The t copula has tail dependence
$\lambda = 2\,t_{{\nu+1}}\big(-\sqrt{{(\nu+1)(1-\rho)/(1+\rho)}}\big)$; the Gaussian has none.

{picture_md(FIG_COPULA, "probability that all four assets crash together, Gaussian vs t copula")}

Joint-crash probabilities come from the multivariate normal and t CDFs; the book's VaR and ES
from one million simulated days.

{
        md_table(
            _copula_table(cp),
            {
                "joint crash, Gaussian": "{:.2e}",
                "joint crash, t": "{:.2e}",
                "VaR99, Gaussian (%)": "{:.3f}",
                "VaR99, t (%)": "{:.3f}",
                "ES97.5, Gaussian (%)": "{:.3f}",
                "ES97.5, t (%)": "{:.3f}",
            },
        )
    }

**Curve stress.** A synthetic seven-tenor Treasury curve driven by level, slope and curvature
factors; an equal-risk book of par bonds. PCA shocks of {pf.SHOCK_SIZE:g} daily standard
deviations, against the reverse stress search: the worst loss among scenarios with
$x'\Sigma^{{-1}}x \le k^2$, where $k^2$ is the 99% quantile of $\chi^2_7$ (Breuer et al. 2009).

{
        md_table(
            _stress_table(st),
            {
                "loss (bp of book)": "{:.1f}",
                "Mahalanobis distance": "{:.2f}",
                "share along the level factor": "{:.1%}",
            },
        )
    }

{_notes_93(hz, cp, st)}
"""


def run(settings: Settings) -> str:
    out = settings.root / OUT
    (out / "figures").mkdir(parents=True, exist_ok=True)
    sp = bk.size_power_study(reps=REPS)
    fz = bk.fz0_study(reps=FZ0_REPS)
    sp.to_csv(out / "backtest_size_power.csv", index=False)
    fz.to_csv(out / "fz0_comparison.csv", index=False)
    dq = bk.dq_simulated_size(reps=DQ_REPS, sims=DQ_SIMS)
    dq.to_csv(out / "dq_simulated_size.csv", index=False)
    hz, cp, st = pf.horizon_study(), pf.copula_study(), pf.stress_study()
    hz.to_csv(out / "sqrt_time.csv", index=False)
    cp.to_csv(out / "copula_joint_crash.csv", index=False)
    st.to_csv(out / "curve_stress.csv", index=False)
    figures(settings)
    return compose(settings)


def figures(settings: Settings) -> None:
    """Render every chart from the saved results, light and dark."""
    out = settings.root / OUT
    sp = pd.read_csv(out / "backtest_size_power.csv")
    hz = pd.read_csv(out / "sqrt_time.csv")
    cp = pd.read_csv(out / "copula_joint_crash.csv")
    save_light_dark(lambda t: _power_figure(sp, t), settings.root / FIG_POWER)
    save_light_dark(lambda t: _horizon_figure(hz, t), settings.root / FIG_HORIZON)
    save_light_dark(lambda t: _copula_figure(cp, t), settings.root / FIG_COPULA)


def compose(settings: Settings) -> str:
    """The README section from saved results."""
    out = settings.root / OUT
    sp = pd.read_csv(out / "backtest_size_power.csv")
    fz = pd.read_csv(out / "fz0_comparison.csv")
    hz = pd.read_csv(out / "sqrt_time.csv")
    cp = pd.read_csv(out / "copula_joint_crash.csv")
    st = pd.read_csv(out / "curve_stress.csv")
    text = block(sp, fz)
    if (out / "dq_simulated_size.csv").exists():
        text += dq_block(pd.read_csv(out / "dq_simulated_size.csv"))
    text += "\n" + block_93(hz, cp, st)
    real = out / "real"
    if (real / "coverage.csv").exists():
        from quant_research.studies.pillar9_real_report import block_real

        text = "\n" + block_real(real, settings.root) + text
    inject_file(settings.root / "README.md", "PILLAR9-SECTION", text)
    return text


STUDY_NAME = "pillar9"  # `qrf study pillar9` (studies/registry.py)
