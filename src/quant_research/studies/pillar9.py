"""Pillar 9: risk engine (VaR, ES, backtests, copulas, stress).

    uv run qrf study pillar9

Simulation only until the pre-registration (step 9.4) is merged and tagged. Step 9.2 measures
the size and power of the backtests (``pillar9_backtests``).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402
from quant_research.studies import pillar9_backtests as bk  # noqa: E402

OUT = Path("reports") / "pillar9"
FIG_POWER = "reports/pillar9/figures/backtest_power.png"
REPS = 2000
FZ0_REPS = 2000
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


def run(settings: Settings) -> str:
    out = settings.root / OUT
    (out / "figures").mkdir(parents=True, exist_ok=True)
    sp = bk.size_power_study(reps=REPS)
    fz = bk.fz0_study(reps=FZ0_REPS)
    sp.to_csv(out / "backtest_size_power.csv", index=False)
    fz.to_csv(out / "fz0_comparison.csv", index=False)
    save_light_dark(lambda t: _power_figure(sp, t), settings.root / FIG_POWER)
    return compose(settings)


def compose(settings: Settings) -> str:
    """The README section from saved results."""
    out = settings.root / OUT
    sp = pd.read_csv(out / "backtest_size_power.csv")
    fz = pd.read_csv(out / "fz0_comparison.csv")
    text = block(sp, fz)
    inject_file(settings.root / "README.md", "PILLAR9-SECTION", text)
    return text


STUDY_NAME = "pillar9"  # `qrf study pillar9` (studies/registry.py)
