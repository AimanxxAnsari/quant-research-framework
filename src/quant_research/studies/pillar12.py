"""Pillar 12: forecast ledger and calibration.

    uv run qrf study pillar12

Step 12.2 is pure simulation (``pillar12_sim``): how well proper scores, CORP reliability
diagrams, the PIT and the Berkowitz test tell good forecasters from bad ones, and how many
resolved forecasts that takes. No real forecast is scored here; real calibration results wait
for the ledger to fill and for the Pillar 12 pre-registration question to be settled.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import NullLocator, PercentFormatter  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import cell, inject_file, md_table  # noqa: E402
from quant_research.studies import pillar12_sim as sim  # noqa: E402

OUT = "reports/pillar12"
FIG_REL = f"{OUT}/figures/corp_reliability.png"
FIG_POWER = f"{OUT}/figures/calibration_power.png"
FIG_PIT = f"{OUT}/figures/pit_histograms.png"
CORP_EQ = r"$$\bar S(p) = \underbrace{\bar S(p) - \bar S(\hat p)}_{\text{MCB}} - \underbrace{\big(\bar S(\bar y) - \bar S(\hat p)\big)}_{\text{DSC}} + \underbrace{\bar S(\bar y)}_{\text{UNC}}$$"  # noqa: E501
FZ0_EQ = r"$$\text{FZ0}(v, e; y) = -\frac{\mathbf 1[y \le v](v - y)}{\alpha e} + \frac{v}{e} + \ln(-e) - 1$$"  # noqa: E501
SHOWN = ("calibrated", "overconfident", "underconfident", "biased up")


def _reliability_figure(curves: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=t.baseline, lw=1.2, zorder=1)
    for i, name in enumerate(SHOWN):
        d = curves[curves["forecaster"] == name]
        ax.step(d["forecast"], d["observed"], where="post", color=t.series[i], lw=1.8, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="forecast probability",
           ylabel="observed frequency (CORP: isotonic fit)")  # fmt: skip
    ax.set_aspect("equal")
    ax.grid(axis="x")
    ax.legend(loc="upper left", labelcolor=t.ink2)
    chart_title(
        ax, "CORP reliability diagram", "1,000 simulated yes/no calls; diagonal = calibrated", t
    )
    fig.tight_layout()
    return fig


def _power_figure(power: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, name in enumerate(sim.CALLERS):
        d = power[power["forecaster"] == name]
        ls = "--" if name in ("calibrated", "climatology") else "-"
        ax.plot(d["calls"], d["flagged"], ls, marker="o", ms=4, color=t.series[i], label=name)
    ref_line(ax, y=0.05, label="5% test size", t=t)
    ax.set_xscale("log")
    ax.set_xticks(list(sim.CALL_COUNTS), [str(n) for n in sim.CALL_COUNTS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(ylim=(0, 1.04), xlabel="number of resolved yes/no calls (52 = one year of weekly calls)",
           ylabel="share of samples flagged\nas miscalibrated at 5%")  # fmt: skip
    ax.legend(loc="center right", labelcolor=t.ink2, fontsize=8.5)
    sub = "MCB resampling test; dashed lines are calibrated callers, so their rate is the test size"
    chart_title(ax, "How many calls before miscalibration shows", sub, t)
    fig.tight_layout()
    return fig


def _pit_figure(pits: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    bins = np.linspace(0, 1, 21)
    for i, (ax, name) in enumerate(zip(axes, sim.DENSITIES, strict=True)):
        u = pits.loc[pits["forecast"] == name, "pit"]
        ax.hist(u, bins=bins, density=True, color=t.series[i], alpha=0.85)
        ax.axhline(1.0, color=t.ink2, lw=1.0)
        ax.set_title(name, fontsize=9.5, loc="left", pad=6, color=t.ink)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("PIT")
    axes[0].set_ylabel("density (flat = calibrated)")
    axes[0].set_ylim(0, 2.6)
    fig.suptitle("PIT histograms, ten simulated years of daily returns (GARCH market)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=t.ink)  # fmt: skip
    fig.tight_layout()
    return fig


def _power_table(power: pd.DataFrame) -> pd.DataFrame:
    wide = power.pivot(index="forecaster", columns="calls", values="flagged")
    wide = wide.loc[list(sim.CALLERS)]
    wide.columns = [f"{c} calls" for c in wide.columns]
    return wide


def _berkowitz_table(bp: pd.DataFrame) -> pd.DataFrame:
    wide = bp.pivot(index="forecast", columns="days", values="rejected").loc[list(sim.DENSITIES)]
    wide.columns = [f"{c} days" for c in wide.columns]
    return wide


def _notes(calls: pd.DataFrame, power: pd.DataFrame, dens: pd.DataFrame, bp: pd.DataFrame,
           tail: pd.DataFrame) -> str:  # fmt: skip
    pw = _power_table(power)
    bw = _berkowitz_table(bp)
    over52, over208 = cell(pw, "overconfident", "52 calls"), cell(pw, "overconfident", "208 calls")
    under52 = cell(pw, "underconfident", "52 calls")
    size = pw.loc[["calibrated", "climatology"]].to_numpy()
    const = "constant variance"
    best, worst = str(calls["Brier"].idxmin()), str(calls["Brier"].idxmax())
    gap = float(np.max(np.abs(calls["Brier"] - (calls["MCB"] - calls["DSC"] + calls["UNC"]))))
    gap_text = "below 1e-12" if gap < 1e-12 else f"{gap:.1e}"
    near = "at or below" if size.max() <= 0.05 else "close to" if size.max() <= 0.10 else "above"
    caught = "only " if cell(bw, const, "2500 days") < 0.8 else ""
    lines = [
        f"- Lowest Brier score: {best}; highest: {worst}. The identity Brier = MCB - DSC + UNC "
        f"holds in every row (largest gap {gap_text}). Climatology has MCB "
        f"{cell(calls, 'climatology', 'MCB'):.4f} and DSC {cell(calls, 'climatology', 'DSC'):.4f}: "
        "calibrated, but it cannot tell events apart.",
        f"- On 1,000 calls the calibrated caller's MCB is {cell(calls, 'calibrated', 'MCB'):.4f}, "
        "above zero because the isotonic fit also follows noise. The resampling test allows for "
        f"that (p = {cell(calls, 'calibrated', 'calibration test p'):.2f}).",
        f"- With one year of weekly calls (52) the test flags an overconfident caller in "
        f"{over52:.0%} of samples and an underconfident one in {under52:.0%}; with four years "
        f"(208), {over208:.0%} for overconfidence. Calibrated callers are flagged in "
        f"{size.min():.0%} to {size.max():.0%} of samples, {near} the 5% size.",
        f"- Berkowitz rejects the true GARCH density in {bw.loc['true GARCH variance'].min():.0%} "
        f"to {bw.loc['true GARCH variance'].max():.0%} of samples (size) and a density that is "
        f"20% too narrow in {cell(bw, 'too narrow (sd x 0.8)', '250 days'):.0%} of one-year "
        f"samples. A constant-variance forecast is caught in {caught}"
        f"{cell(bw, const, '250 days'):.0%} of one-year samples and "
        f"{cell(bw, const, '2500 days'):.0%} of ten-year ones. The test looks only at the mean, "
        "variance and first-order autocorrelation of the transformed PIT, not at volatility "
        "clustering.",
        f"- Lowest log score: {dens['log score'].idxmin()}. For the 2.5% tail, FZ0 prefers the "
        f"true VaR and ES in {cell(tail, const, 'truth has lower FZ0 (4-year samples)'):.0%} "
        "of four-year samples against the constant-variance forecast and "
        f"{cell(tail, 'too narrow (sd x 0.8)', 'truth has lower FZ0 (4-year samples)'):.0%} "
        "against the too-narrow one.",
    ]
    return "\n".join(lines)


def block(calls: pd.DataFrame, power: pd.DataFrame, dens: pd.DataFrame, bp: pd.DataFrame,
          tail: pd.DataFrame) -> str:  # fmt: skip
    tail_shown = tail.copy()
    col = "truth has lower FZ0 (4-year samples)"
    tail_shown[col] = [("reference" if k == "true GARCH variance" else f"{v:.0%}")
                       for k, v in tail[col].items()]  # fmt: skip
    return f"""
### Step 12.2: scoring forecasts with known answers (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar12`. Every number
below is computed by that command. No real forecast is scored yet: the ledger (step 12.1,
[design](docs/design/forecast-ledger.md)) starts empty and fills from the coordinator's weekly
logging command.

Yes/no calls are scored with the Brier score, split by CORP (Dimitriadis, Gneiting and Jordan
2021) into miscalibration, discrimination and uncertainty, where $\\hat p$ is the isotonic
(PAV) recalibration of $p$ and $\\bar y$ the event rate:

{CORP_EQ}

{picture_md(FIG_REL, "CORP reliability diagram for four simulated forecasters")}

**1,000 simulated calls** (true probabilities from Beta(2, 2); the calibration test redraws
outcomes from the forecasts 499 times):

{
        md_table(
            calls,
            {
                "Brier": "{:.4f}",
                "MCB": "{:.4f}",
                "DSC": "{:.4f}",
                "UNC": "{:.4f}",
                "log score": "{:.4f}",
                "calibration test p": "{:.3f}",
            },
        )
    }

{picture_md(FIG_POWER, "share of samples flagged as miscalibrated by number of calls")}

**Share flagged as miscalibrated at 5%** (400 samples per cell, 99 redraws each):

{md_table(_power_table(power), "{:.0%}")}

Density forecasts of daily returns are judged by the probability integral transform
$u_t = F_t(y_t)$, uniform and independent when $F_t$ is right, and the Berkowitz (2001)
likelihood-ratio test on $\\Phi^{{-1}}(u_t)$. The market is GARCH(1,1) with 0.6% daily
volatility.

{picture_md(FIG_PIT, "PIT histograms for four density forecasts")}

**Ten simulated years (2,500 days):**

{
        md_table(
            dens,
            {
                "log score": "{:.4f}",
                "Berkowitz LR": "{:.1f}",
                "Berkowitz p": "{:.2g}",
                "PIT sd of z": "{:.3f}",
            },
        )
    }

**Berkowitz rejection rate at 5%** (400 samples per cell):

{md_table(_berkowitz_table(bp), "{:.0%}")}

**VaR and ES at 2.5%**, pinball loss for VaR and FZ0 (Patton, Ziegel and Chen 2019) for both:

{FZ0_EQ}

{md_table(tail_shown, {"pinball vs truth": "{:.3f}", "FZ0 minus truth": "{:.4f}"})}

{_notes(calls, power, dens, bp, tail)}
"""


def run(settings: Settings) -> str:
    out: Path = settings.root / OUT
    (out / "figures").mkdir(parents=True, exist_ok=True)
    sim.calls_table().to_csv(out / "calls.csv")
    curves = sim.reliability_curves()
    curves.to_csv(out / "reliability_curves.csv", index=False)
    power = sim.detection_power(reps=400)
    power.to_csv(out / "calibration_power.csv", index=False)
    dens, pits = sim.density_table()
    dens.to_csv(out / "density.csv")
    sim.berkowitz_power(reps=400).to_csv(out / "berkowitz_power.csv", index=False)
    sim.tail_table().to_csv(out / "tail.csv")
    save_light_dark(lambda t: _reliability_figure(curves, t), settings.root / FIG_REL)
    save_light_dark(lambda t: _power_figure(power, t), settings.root / FIG_POWER)
    save_light_dark(lambda t: _pit_figure(pits, t), settings.root / FIG_PIT)
    return compose(settings)


def compose(settings: Settings) -> str:
    """The README section from the saved results."""
    out = settings.root / OUT
    text = block(
        pd.read_csv(out / "calls.csv", index_col=0),
        pd.read_csv(out / "calibration_power.csv"),
        pd.read_csv(out / "density.csv", index_col=0),
        pd.read_csv(out / "berkowitz_power.csv"),
        pd.read_csv(out / "tail.csv", index_col=0),
    )
    inject_file(settings.root / "README.md", "PILLAR12-SECTION", text)
    return text


STUDY_NAME = "pillar12"  # `qrf study pillar12` (studies/registry.py)
