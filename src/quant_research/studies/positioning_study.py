"""Pillar 3 real-data study, exactly as pre-registered (docs/projects/pillar-3/PREREGISTRATION.md).

    uv run qrf study positioning

Managed-money net positioning (CFTC) against EIA inventory surprises, crude and gas. Writes
``reports/positioning/`` and the README's POSITIONING block. Live public data: the block states
its data-through date.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.data import access  # noqa: E402
from quant_research.data.settings import Settings  # noqa: E402
from quant_research.futures.positioning import (  # noqa: E402
    align,
    deviation_from_norm,
    holm_adjust,
    lead_lag,
    net_positioning,
    seasonal_surprise,
)
from quant_research.plotting import Theme, legend_top, picture_md, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402

# market -> (COT root, EIA series, divisor to the reported unit, unit)
MARKETS = {
    "crude": ("CL", "WCESTUS1", 1e3, "million barrels"),
    "gas": ("NG", "NW2_EPG0_SWO_R48_BCF", 1.0, "Bcf"),
}
OUT = "reports/positioning"
FMT = {
    "horizon": "{:.0f}",
    "effect of 1 sd": "{:+.3f}",
    "stderr of effect": "{:.3f}",
    "t": "{:+.2f}",
    "p": "{:.4f}",
    "p (Holm)": "{:.4f}",
    "R2": "{:.3f}",
    "weeks": "{:.0f}",
}


def _market(
    settings: Settings, root: str, stock_id: str, scale: float
) -> tuple[pd.DataFrame, pd.Series]:
    ids = [f"COT_{root}_MM_LONG", f"COT_{root}_MM_SHORT", f"COT_{root}_OI"]
    cot = access.series(settings, ids)
    net = net_positioning(cot.iloc[:, 0], cot.iloc[:, 1], cot.iloc[:, 2])
    stocks = access.series(settings, [stock_id])[stock_id] / scale
    df = align(net, seasonal_surprise(stocks)).dropna(subset=["surprise"])
    return df, deviation_from_norm(stocks)


def _levels_figure(data: dict[str, tuple[pd.DataFrame, pd.Series]], t: Theme) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for ax, (name, (df, dev)) in zip(axes, data.items(), strict=True):
        ax.plot(df.index, df["net"], color=t.series[0], lw=1.2)
        ax2 = ax.twinx()
        d = dev.loc[df.index.min() :]
        ax2.plot(d.index, d, color=t.series[1], lw=1.0)
        ax2.tick_params(colors=t.muted)
        ax2.grid(False)
        ax.set_ylabel("net % of OI", color=t.series[0])
        ax2.set_ylabel("stocks vs norm %", color=t.series[1])
        chart_title(
            ax,
            f"{name.capitalize()}: positioning (blue) and stocks vs norm (orange)",
            "levels, context only: both are persistent, so co-movement is not evidence",
            t,
        )
    fig.tight_layout()
    return fig


def _coef_figure(table: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (name, g) in enumerate(table.groupby("market", sort=False)):
        x = g["horizon"].to_numpy() + (k - 0.5) * 0.18
        ax.errorbar(
            x,
            g["effect of 1 sd"],
            yerr=1.96 * g["stderr of effect"],
            fmt="o",
            color=t.series[k],
            capsize=3,
            label=str(name),
        )
    ax.axhline(0, color=t.baseline, lw=1)
    ax.set_xticks([1, 2, 3, 4], ["+1 week", "+2", "+3", "+4"])
    ax.set_ylabel("change in net position, points of OI")
    legend_top(ax, 2, t, loc="upper right")
    chart_title(
        ax,
        "Effect of a one-sd inventory surprise on managed money",
        "coefficient with 95% interval (Newey-West), weeks after the report",
        t,
    )
    fig.tight_layout()
    return fig


def results(data: dict[str, tuple[pd.DataFrame, pd.Series]]) -> pd.DataFrame:
    """The eight pre-registered tests, with Holm-adjusted p-values."""
    rows = []
    for name, (df, _) in data.items():
        for r in lead_lag(df):
            rows.append(
                {
                    "market": name,
                    "horizon": r.horizon,
                    "effect of 1 sd": r.b * r.sd_surprise,
                    "stderr of effect": r.stderr * r.sd_surprise,
                    "t": r.t,
                    "p": r.p,
                    "R2": r.r2,
                    "weeks": r.n,
                    "sd of surprise": r.sd_surprise,
                    "from": f"{df.index.min():%Y-%m-%d}",
                }
            )
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm_adjust(table["p"].tolist())
    return table


def verdict(table: pd.DataFrame) -> str:
    sig = table[table["p (Holm)"] < 0.05]
    if sig.empty:
        return (
            f"None of the {len(table)} tests is significant after Holm correction: no detectable "
            "effect of inventory surprises on managed money in the following weeks."
        )
    names = ", ".join(
        f"{m} +{int(h)} week ({float(e):+.2f})"
        for m, h, e in zip(sig["market"], sig["horizon"], sig["effect of 1 sd"], strict=True)
    )
    negative = int((sig["effect of 1 sd"] < 0).sum())
    return (
        f"{len(sig)} of {len(table)} tests are significant after Holm correction ({names}); "
        f"{negative} of them have the expected negative sign."
    )


def run(settings: Settings) -> str:
    data = {
        name: _market(settings, root, sid, scale) for name, (root, sid, scale, _) in MARKETS.items()
    }
    table = results(data)
    out = settings.root / OUT
    (out / "figures").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "results.csv", index=False)
    through = max(df.index.max() for df, _ in data.values())
    summary = {"data_through": f"{through:%Y-%m-%d}", "tests": len(table)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_light_dark(lambda t: _levels_figure(data, t), out / "figures" / "levels.png")
    save_light_dark(lambda t: _coef_figure(table, t), out / "figures" / "effects.png")

    h1 = table[table["horizon"] == 1].set_index("market")
    start = {m: str(h1.loc[m, "from"]) for m in MARKETS}
    sd = h1["sd of surprise"].astype(float).to_dict()
    eff1 = h1["effect of 1 sd"].astype(float).to_dict()
    r2_max = float(table["R2"].max())
    cols = ["market", "horizon", "effect of 1 sd", "stderr of effect", "t", "p", "p (Holm)"]
    shown = table[[*cols, "R2", "weeks"]].set_index("market")
    block = f"""
Pre-registered ([plan](docs/projects/pillar-3/PREREGISTRATION.md), tag
`pillar3-preregistration`) and run once as written. Data through {through:%Y-%m-%d} (CFTC and EIA,
public domain); regenerate with `uv run qrf study positioning`, and the numbers move as new weeks
arrive. Crude from {start["crude"]}, gas from {start["gas"]}.

$$\\Delta net_{{k+h}} = a + b\\,s_k + c\\,\\Delta net_k + e,$$

with $net$ managed money's net position in points of open interest and $s_k$ the inventory
surprise (stock change minus the five-year average for that week) published after position date
$k$. "Effect of 1 sd" is $b$ times one standard deviation of the surprise ({sd["crude"]:.2f}
million barrels for crude, {sd["gas"]:.1f} Bcf for gas).

{md_table(shown, FMT)}

{verdict(table)} One week after the report the effect of a one-sd surprise is
{eff1["crude"]:+.3f} points of open interest for crude and {eff1["gas"]:+.3f} for gas. The
regressions explain at most {r2_max:.1%} of the weekly changes ($R^2$, including the lagged
change).

{picture_md(f"{OUT}/figures/effects.png", "effects by horizon")}

{picture_md(f"{OUT}/figures/levels.png", "positioning and stocks in levels")}

Limits: no prices are used (ADR-0020), so an effect could run through the price move an
inventory surprise causes; positions are weekly snapshots; holiday delays are not modelled.
"""
    inject_file(settings.root / "README.md", "POSITIONING", block)
    return block


STUDY_NAME = "positioning"  # `qrf study positioning` (studies/registry.py)
