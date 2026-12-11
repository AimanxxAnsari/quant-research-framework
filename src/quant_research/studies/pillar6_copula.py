"""Pillar 6, step 6.5b: can the copula family be told apart on a realistic sample?

Part of ``uv run qrf study pillar6``. Pure simulation with fixed seeds: draw from each family at
a known Kendall tau, fit all families, and record how often AIC picks the true one and how far
the fitted tau is from the truth, for one year and four years of daily data.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from scipy import optimize  # noqa: E402

from quant_research.pairs.copula import FAMILIES, Copula, fit_copulas, sample  # noqa: E402
from quant_research.plotting import Theme, legend_top, picture_md, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import md_table  # noqa: E402

TAUS, LENGTHS, NU = (0.3, 0.5), (250, 1000), 4.0


def copula_at_tau(family: str, tau: float) -> Copula:
    """The member of ``family`` with Kendall's tau equal to ``tau`` (Student-t with nu = 4)."""
    if family in ("gaussian", "student_t"):
        nu = NU if family == "student_t" else math.inf
        return Copula(family, math.sin(math.pi * tau / 2), nu)
    if family == "clayton":
        return Copula(family, 2 * tau / (1 - tau))
    if family == "gumbel":
        return Copula(family, 1 / (1 - tau))
    th = optimize.brentq(lambda t: Copula("frank", t).tau() - tau, 1e-3, 60.0)
    return Copula("frank", float(th))


def selection_study(reps: int = 25) -> pd.DataFrame:
    """Share of samples where AIC picks the true family, and the median absolute tau error."""
    rows = []
    for fam in FAMILIES:
        for tau in TAUS:
            true = copula_at_tau(fam, tau)
            for n in LENGTHS:
                hits, errs = 0, []
                for s in range(reps):
                    u, v = sample(true, n, np.random.default_rng(99_000 + 31 * s + n))
                    best = fit_copulas(u, v)[0]
                    hits += best.family == fam
                    errs.append(abs(best.tau() - tau))
                rows.append({"family": fam, "tau": tau, "days": n, "picked": hits / reps,
                             "tau error": float(np.median(errs))})  # fmt: skip
    return pd.DataFrame(rows)


def _table(sel: pd.DataFrame) -> pd.DataFrame:
    cols: dict[str, list[float]] = {}
    for tau in TAUS:
        for n in LENGTHS:
            d = sel[(sel["tau"] == tau) & (sel["days"] == n)]
            picked = dict(zip(d["family"].astype(str), d["picked"].astype(float), strict=True))
            cols[f"tau {tau}, {n:,} days"] = [picked[f] for f in FAMILIES]
    out = pd.DataFrame(cols, index=pd.Index(list(FAMILIES), name="true family"))
    return out


def _figure(sel: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(FAMILIES))
    d = sel[sel["tau"] == TAUS[-1]]
    for i, n in enumerate(LENGTHS):
        vals = [float(d[(d["family"] == f) & (d["days"] == n)]["picked"].iloc[0]) for f in FAMILIES]
        ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=t.series[i], label=f"{n:,} days")
    # every bar crosses the guessing line, so it is named in the legend, not on the plot
    ax.axhline(1 / len(FAMILIES), color=t.ink2, lw=1.2, zorder=1, label="guessing (1 in 5)")
    ax.set_xticks(x, [f.replace("_", "-") for f in FAMILIES])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(ylabel="AIC picks the true family", ylim=(0, 1.18))
    sub = f"Kendall tau {TAUS[-1]}; 25 simulated samples per bar"
    chart_title(ax, "How often AIC picks the true copula family", sub, t)
    legend_top(ax, ncol=3, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def block(out: Path) -> str:
    """Run the study, save the CSV and chart, return the README text."""
    sel = selection_study()
    sel.to_csv(out / "copula_selection.csv", index=False)
    save_light_dark(lambda t: _figure(sel, t), out / "figures" / "copula_selection.png")
    short, long_ = LENGTHS
    by_n = {n: float(sel[sel["days"] == n]["picked"].mean()) for n in LENGTHS}
    err = {n: float(sel[sel["days"] == n]["tau error"].median()) for n in LENGTHS}
    worst = sel[sel["days"] == short].groupby("family")["picked"].mean().idxmin()
    return f"""
### Copulas when the answer is known

Five families (Gaussian, Student-t with $\\nu = 4$, Clayton, Gumbel, Frank) fitted by maximum
pseudo-likelihood on ranks, best by AIC. Samples drawn from each family at a known Kendall tau.
Share of samples where AIC picks the true family:

{picture_md("reports/pillar6/figures/copula_selection.png", "copula family selection")}

{md_table(_table(sel), "{:.0%}")}

- Averaged over families and tau, AIC picks the true family {by_n[short]:.0%} of the time with
  {short:,} days and {by_n[long_]:.0%} with {long_:,} days; the hardest family at {short:,}
  days is {str(worst).replace("_", "-")}. The median error in the fitted tau is {err[short]:.3f}
  and {err[long_]:.3f}.
- These samples come from one clean family each; real returns need not follow any of the five,
  so AIC choosing a family on real data says which fits best, not which is true.
"""
