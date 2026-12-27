"""Pillar 10: portfolio construction.

    uv run qrf study pillar10

Step 10.2 is pure simulation (``pillar10_sim``): estimated allocations valued with the true
parameters of two stylised markets, against the true optimum and 1/N. The real-data
comparison (step 10.6, ``qrf study pillar10-real``) saves its own results; ``compose`` puts
that block first when the results exist, then the simulation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.portfolio.simulate import (  # noqa: E402
    MarketSpec,
    TrueMarket,
    one_factor_market,
    stylised_market,
)
from quant_research.reporting import cell, inject_file, md_table  # noqa: E402
from quant_research.studies import pillar10_real_report as real_report  # noqa: E402
from quant_research.studies import pillar10_sim as sim  # noqa: E402

SECTION = "PILLAR10-SECTION"
FORMULA = (
    r"$$\text{SR}(w) = \frac{w'\mu}{\sqrt{w'\Sigma w}}\sqrt{12}, \qquad "
    r"\text{CE}(w) = 12\Big(w'\mu - \frac{\gamma}{2} w'\Sigma w\Big),\ \gamma = "
    f"{sim.RISK_AVERSION:g}.$$"
)
FIG_WINDOW = "reports/pillar10/figures/sharpe_by_window.png"
FIG_SPREAD = "reports/pillar10/figures/sharpe_spread_120.png"
MARKETS = {"similar": "similar assets", "bonds_fx": "bonds and currencies"}
FOCUS = (60, 120)  # 5 and 10 years: the windows a real study can afford


def _market(key: str) -> TrueMarket:
    return one_factor_market() if key == "similar" else stylised_market()


def run_all(cfg: sim.SimConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Long-only and unconstrained summaries and the truth table for both markets."""
    longs: list[pd.DataFrame] = []
    shorts: list[pd.DataFrame] = []
    refs: dict[str, pd.Series] = {}
    for key in MARKETS:
        mk = _market(key)
        ref = sim.truth(mk, cfg.risk_aversion)
        refs[key] = ref
        for methods, out in ((sim.long_only_methods(), longs),
                             (sim.unconstrained_methods(), shorts)):  # fmt: skip
            runs, stab = sim.run_grid(methods, cfg, mk)
            s = sim.summary_all(runs, stab, ref)
            s.insert(0, "market", key)
            out.append(s)
    return pd.concat(longs), pd.concat(shorts), pd.DataFrame(refs)


# ------------------------------------------------------------------ charts


def _window_figure(longs: pd.DataFrame, refs: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    methods = list(dict.fromkeys(longs["method"]))
    colours = {m: t.ink if m == sim.BENCHMARK else t.series[(i - 1) % len(t.series)]
               for i, m in enumerate(methods)}  # fmt: skip
    for ax, (key, label) in zip(axes, MARKETS.items(), strict=True):
        d = longs[longs["market"] == key]
        for m in methods:
            g = d[d["method"] == m]
            dash = "--" if m == sim.BENCHMARK else "-"
            ax.plot(g["window"] / 12, g["mean Sharpe"], dash, color=colours[m], lw=1.6,
                    marker="o", ms=3)  # fmt: skip
        ref_line(ax, y=cell(refs, "max Sharpe, long only", key),
                 label="true optimum (long only)", t=t)  # fmt: skip
        ax.set_xscale("log")
        years = sorted(d["window"].unique() / 12)
        ax.set_xticks(years, [f"{y:g}" for y in years])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("estimation window, years of monthly returns")
        ax.set_title(label, loc="left", fontsize=10.5, pad=8)
    axes[0].set_ylabel("true annual Sharpe ratio\n(mean over windows)")
    handles = [Line2D([], [], color=colours[m], lw=1.6, ls="--" if m == sim.BENCHMARK else "-",
                      label=m) for m in methods]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, labelcolor=t.ink2,
               bbox_to_anchor=(0.5, -0.12))  # fmt: skip
    fig.suptitle("How long an estimation window each method needs", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold", color=t.ink)  # fmt: skip
    fig.text(0.01, 0.905, "Weights estimated on simulated windows, valued with the true "
             "parameters", fontsize=9, color=t.ink2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def _spread_figure(longs: pd.DataFrame, refs: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    methods = list(dict.fromkeys(longs["method"]))
    ys = np.arange(len(methods))[::-1]
    for ax, (key, label) in zip(axes, MARKETS.items(), strict=True):
        d = longs[(longs["market"] == key) & (longs["window"] == 120)].set_index("method")
        for y, m in zip(ys, methods, strict=True):
            c = t.ink2 if m == sim.BENCHMARK else t.series[0]
            ax.plot([d.loc[m, "10th pct"], d.loc[m, "90th pct"]], [y, y], color=c, lw=3,
                    alpha=0.5, solid_capstyle="butt")  # fmt: skip
            ax.plot(d.loc[m, "mean Sharpe"], y, "o", color=c, ms=6)
        ref_line(ax, x=cell(refs, "max Sharpe, long only", key), label="true optimum",
                 t=t)  # fmt: skip
        ax.set_yticks(ys, methods)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("true annual Sharpe ratio")
        ax.set_title(label, loc="left", fontsize=10.5, pad=14)
    fig.suptitle("Spread of outcomes from a 10-year window", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold", color=t.ink)  # fmt: skip
    fig.text(0.01, 0.895, "Dot: mean; bar: 10th to 90th percentile across simulated windows",
             fontsize=9, color=t.ink2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    return fig


# ------------------------------------------------------------------ text


def _focus_table(longs: pd.DataFrame, key: str, window: int) -> pd.DataFrame:
    d = longs[(longs["market"] == key) & (longs["window"] == window)].set_index("method")
    cols = ["mean Sharpe", "10th pct", "90th pct", "beats 1/N", "CE loss, % a year", "turnover"]
    return d[cols]


def _crossing(longs: pd.DataFrame, key: str) -> pd.Series:
    d = longs[longs["market"] == key]
    table = d.pivot_table(index="method", columns="window", values="mean Sharpe")
    return sim.first_window_beating(table)


def _years(months: float) -> str:
    return "never on the grid (up to 500 years)" if np.isnan(months) else f"{months / 12:g} years"


def _notes(longs: pd.DataFrame, shorts: pd.DataFrame, refs: pd.DataFrame) -> str:
    def at(key: str, w: int, m: str, col: str, frame: pd.DataFrame = longs) -> float:
        d = frame[(frame["market"] == key) & (frame["window"] == w)].set_index("method")
        return cell(d, m, col)

    sim_cross, bf_cross = _crossing(longs, "similar"), _crossing(longs, "bonds_fx")
    best_bf = str(_focus_table(longs, "bonds_fx", 120)["mean Sharpe"].idxmax())
    best_sim = str(_focus_table(longs, "similar", 120)["mean Sharpe"].drop(sim.BENCHMARK).idxmax())
    one_sim, one_bf = cell(refs, "1/N Sharpe", "similar"), cell(refs, "1/N Sharpe", "bonds_fx")
    opt_sim = cell(refs, "max Sharpe, long only", "similar")
    opt_bf = cell(refs, "max Sharpe, long only", "bonds_fx")
    mv, smv = sim.SAMPLE_MV, "shrunk mean-variance"
    spec = MarketSpec()
    vol_ratio = max(spec.fx_vol, *spec.bond_vols) / min(spec.fx_vol, *spec.bond_vols)
    risk_based = [m.name for m in sim.long_only_methods()
                  if m.name not in (sim.BENCHMARK, mv, smv)]  # fmt: skip
    risk_beat = min(at("bonds_fx", 120, m, "beats 1/N") for m in risk_based)
    beat_text = ("every simulated window" if risk_beat >= 1.0
                 else f"at least {risk_beat:.0%} of simulated windows")  # fmt: skip
    lines = [
        f"- **Similar assets (the DeMiguel et al. setting).** 1/N has a true Sharpe of "
        f"{one_sim:.2f} against {opt_sim:.2f}"
        f" for the true optimum. With a 10-year window the best other method is {best_sim} at "
        f"{at('similar', 120, best_sim, 'mean Sharpe'):.2f}. Sample mean-variance needs "
        f"{_years(sim_cross[mv])} of data before it beats 1/N on average and stays ahead; "
        f"shrunk mean-variance needs {_years(sim_cross[smv])}.",
        f"- **Bonds and currencies.** Volatilities differ {vol_ratio:.0f}-fold, so 1/N (capital "
        f"weights) is far from optimal: {one_bf:.2f} against "
        f"{opt_bf:.2f}. With a 10-year window {best_bf} "
        f"does best at {at('bonds_fx', 120, best_bf, 'mean Sharpe'):.2f}, and every risk-based "
        f"method beats 1/N in {beat_text}. Here 1/N is a "
        "weak benchmark, not a hard one: sample mean-variance beats it on average from a window of "
        f"{_years(bf_cross[mv])}.",
        f"- **Instability.** Re-estimating on a fresh 10-year window moves "
        f"{at('bonds_fx', 120, mv, 'turnover'):.0%} of the sample mean-variance portfolio "
        f"(one-way turnover) and {at('bonds_fx', 120, smv, 'turnover'):.0%} of the shrunk one, "
        f"against {at('bonds_fx', 120, 'min variance (sample)', 'turnover'):.0%} for sample "
        f"minimum variance and {at('bonds_fx', 120, 'HRP', 'turnover'):.0%} for HRP. "
        "Sample mean-variance and sample minimum variance share the covariance estimate, so the "
        "gap comes from the estimated means.",
        f"- **Short selling.** Without the long-only constraint, sample mean-variance from a "
        f"10-year window on bonds and currencies has a mean true Sharpe of "
        f"{at('bonds_fx', 120, mv, 'mean Sharpe', shorts):.2f} (long only: "
        f"{at('bonds_fx', 120, mv, 'mean Sharpe'):.2f}; the true unconstrained optimum is "
        f"{cell(refs, 'max Sharpe, unconstrained', 'bonds_fx'):.2f}). But it runs a gross "
        f"exposure of {at('bonds_fx', 120, mv, 'gross', shorts):.1f} times capital, so its "
        f"certainty-equivalent loss is {at('bonds_fx', 120, mv, 'CE loss, % a year', shorts):.1f}"
        "% a year against the long-only optimum: estimation error shows up as risk, not as a "
        "lower Sharpe ratio.",
        f"- Minimum variance holds the low-volatility assets. In the similar-asset market these "
        f"have the lowest Sharpe ratios by construction, which is why it scores "
        f"{at('similar', 120, 'min variance (sample)', 'mean Sharpe'):.2f} there.",
    ]
    return "\n".join(lines)


def block(longs: pd.DataFrame, shorts: pd.DataFrame, refs: pd.DataFrame, reps: int) -> str:
    pct = {"beats 1/N": "{:.0%}", "turnover": "{:.0%}", "CE loss, % a year": "{:.2f}"}
    fmt = {c: pct.get(c, "{:.2f}") for c in ["mean Sharpe", "10th pct", "90th pct", *pct]}
    windows = ", ".join(f"{w / 12:g}" for w in sorted(longs["window"].unique()))
    return f"""
### Step 10.2: how much do estimated allocations lose? (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar10`. Every number
below is computed by that command. Following DeMiguel, Garlappi and Uppal (2009), each method
estimates its weights from a window of monthly returns drawn from a market whose true means
$\\mu$ and covariance $\\Sigma$ are known, and the weights are then valued with the truth:

{FORMULA}

Two markets, both 16 assets with parameters written down by hand (no data was used):
*similar assets* (vols 14% to 22%, Sharpe ratios 0.25 to 0.45, all correlations 0.6) and
*bonds and currencies* (7 bond-like assets with vols 0.7% to 9% and correlations
$0.9^{{|i-j|}}$, 9 currencies at 9% vol with correlation 0.5, no cross-correlation). Windows of
{windows} years, {reps} windows each. All methods are long only and fully invested.

{picture_md(FIG_WINDOW, "mean true Sharpe ratio by estimation window and method")}

{picture_md(FIG_SPREAD, "spread of true Sharpe ratios from a 10-year window")}

**10-year window, similar assets** (beats 1/N: share of windows with a higher true Sharpe;
CE loss against the true long-only mean-variance portfolio; turnover between two independent
windows):

{md_table(_focus_table(longs, "similar", 120), fmt)}

**10-year window, bonds and currencies:**

{md_table(_focus_table(longs, "bonds_fx", 120), fmt)}

{_notes(longs, shorts, refs)}

Optimiser failures across the whole grid: {int(longs["failures"].sum() + shorts["failures"].sum())}.
"""


def run(settings: Settings) -> str:
    out: Path = settings.root / "reports" / "pillar10"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    cfg = sim.SimConfig()
    longs, shorts, refs = run_all(cfg)
    longs.to_csv(out / "sim_long_only.csv", index=False)
    shorts.to_csv(out / "sim_unconstrained.csv", index=False)
    refs.to_csv(out / "sim_truth.csv")
    save_light_dark(lambda t: _window_figure(longs, refs, t), settings.root / FIG_WINDOW)
    save_light_dark(lambda t: _spread_figure(longs, refs, t), settings.root / FIG_SPREAD)
    return compose(settings, cfg.reps)


def compose(settings: Settings, reps: int = sim.REPS) -> str:
    """The README section from saved results."""
    out = settings.root / "reports" / "pillar10"
    longs = pd.read_csv(out / "sim_long_only.csv")
    shorts = pd.read_csv(out / "sim_unconstrained.csv")
    refs = pd.read_csv(out / "sim_truth.csv", index_col=0)
    text = block(longs, shorts, refs, reps)
    if (real_report.real_dir(settings.root) / "h1.csv").exists():
        text = real_report.block(settings.root) + text
    inject_file(settings.root / "README.md", SECTION, text)
    return text


STUDY_NAME = "pillar10"  # `qrf study pillar10` (studies/registry.py)
