"""Pillar 7 README section and charts, built only from the saved results in reports/pillar7/.

Every number in the text is read from those files; nothing is typed by hand. Once all five
headline tests exist the section opens with their Holm adjustment (``pillar7_holm``).

    uv run qrf study pillar7

rebuilds the section and charts from the saved results without touching the warehouse.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
import matplotlib.dates
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, end_label, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import cell, inject_file, md_table  # noqa: E402
from quant_research.studies import pillar7_holm  # noqa: E402

log = logging.getLogger(__name__)

ALPHA = 0.05
LABELS = {"top_bottom": "HML_FX (top 3 - bottom 3)", "rank": "Rank weights",
          "dollar": "Dollar factor (long all)"}  # fmt: skip
CURRENCY_ORDER = ("EUR", "GBP", "AUD", "NZD", "JPY", "CHF", "CAD", "NOK", "SEK")


def _growth_figure(series: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    order = ["top_bottom", "rank", "dollar"]
    ends: list[tuple[str, pd.Timestamp, float]] = []
    for i, col in enumerate(order):
        x = series[col].dropna()
        wealth = (1.0 + x).cumprod()
        ax.plot(wealth.index, wealth.to_numpy(), color=t.series[i], lw=1.8 if i == 0 else 1.3)
        ends.append((col, wealth.index[-1], float(wealth.iloc[-1])))
    # end labels sorted top to bottom and kept at least 9% apart (log scale) so none touch
    ends.sort(key=lambda e: -e[2])
    placed: list[float] = []
    for col, when, level in ends:
        y = level if not placed else min(level, placed[-1] / 1.09)
        placed.append(y)
        end_label(ax, when, y, LABELS[col], t)
    ax.set_yscale("log")
    ticks = [0.75, 1, 1.5, 2, 3, 4, 6, 8]
    lo, hi = ax.get_ylim()
    ax.set_yticks([v for v in ticks if lo <= v <= hi])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ref_line(ax, y=1.0, t=t, color=t.baseline)
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_xlim(series.index[0], series.index[-1] + pd.DateOffset(years=8))
    last_year = series.index[-1].year // 5 * 5
    years = [pd.Timestamp(f"{y}-01-01") for y in range(1990, last_year + 1, 5)]
    ax.set_xticks(matplotlib.dates.date2num(years))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    chart_title(ax, "Currency carry on nine majors",
                "Excess return over USD cash after 1 bp costs, monthly rebalancing", t)  # fmt: skip
    return fig


def _fama_figure(fama: pd.DataFrame, t: Theme) -> plt.Figure:
    rows = [*CURRENCY_ORDER, "pooled (fixed effects)"]
    data = fama.loc[rows]
    y = np.arange(len(rows))[::-1].astype(float)
    y[-1] -= 0.5  # a little gap before the pooled row
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for yi, (name, r) in zip(y, data.iterrows(), strict=True):
        pooled = str(name).startswith("pooled")
        color = t.series[1] if pooled else t.series[0]
        half = 1.96 * float(r["stderr"])
        ax.plot([r["slope"] - half, r["slope"] + half], [yi, yi], color=color, lw=1.6)
        ax.plot([r["slope"]], [yi], "o", color=color, ms=6 if pooled else 5)
    ref_line(ax, x=1.0, label="UIP: slope 1", t=t)
    ref_line(ax, x=0.0, t=t, color=t.baseline)
    ax.set_yticks(y, ["Pooled" if str(r).startswith("pooled") else str(r) for r in rows])
    ax.set_ylim(y.min() - 0.6, y.max() + 1.0)  # room for the reference-line label on top
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Slope of the next month's currency change on the forward premium (95% interval)")
    chart_title(
        ax, "The forward-premium regression", "Fama (1984), monthly, CIP forward premium", t
    )
    return fig


def _p(p: float) -> str:
    return "below 0.0001" if p < 1e-4 else f"{p:.4f}"


def _pct(v: float, digits: int = 1) -> str:
    return f"{100 * v:.{digits}f}%"


def _carry_text(carry: pd.DataFrame, meta: dict[str, object]) -> str:
    h = "top_bottom x1"
    p, t_stat = cell(carry, h, "p"), cell(carry, h, "t")
    verdict = "below" if p < ALPHA else "not below"
    early, late = (
        cell(carry, "top_bottom x1 to 2008", "mean_ann"),
        cell(carry, "top_bottom x1 from 2009", "mean_ann"),
    )
    dol_late = cell(carry, "dollar x1 from 2009", "mean_ann")
    return (
        f"**H1, FX carry.** HML_FX earned {_pct(cell(carry, h, 'mean_ann'))} a year over USD "
        f"cash after costs, with volatility {_pct(cell(carry, h, 'vol_ann'))} and a Sharpe "
        f"ratio of {cell(carry, h, 'sharpe'):.2f}, over {int(cell(carry, h, 'months'))} months "
        f"from {int(cell(carry, h, 'first'))} to {int(cell(carry, h, 'last'))} (data through "
        f"{meta['data_through']}). The Newey-West t-statistic is {t_stat:.2f}; the unadjusted "
        f"p-value, {p:.4f}, is {verdict} 0.05; the Holm-adjusted value is in the summary "
        f"above. It earned {_pct(early)} a year "
        f"to 2008 and {_pct(late)} after; the dollar factor earned {_pct(dol_late)} after 2008. "
        f"The worst drawdown was {_pct(cell(carry, h, 'max_drawdown'))}. Costs matter little "
        f"at monthly rebalancing: at three times the assumed cost the return is "
        f"{_pct(cell(carry, 'top_bottom x3', 'mean_ann'))} a year."
    )


def _fama_text(fama: pd.DataFrame) -> str:
    r = "pooled (fixed effects)"
    b, se, p = cell(fama, r, "slope"), cell(fama, r, "stderr"), cell(fama, r, "p_vs_one")
    verdict = "rejected" if p < ALPHA else "not rejected"
    below_zero = sum(cell(fama, c, "slope") < 0 for c in CURRENCY_ORDER)
    return (
        f"**H2, the forward-premium puzzle.** The pooled slope is {b:.2f} (Driscoll-Kraay "
        f"standard error {se:.2f}, {int(cell(fama, r, 'n'))} currency-months). Uncovered "
        f"interest parity (slope 1) is {verdict} at 5% before adjustment (p = {p:.4f}). "
        f"{below_zero} of 9 currencies have a negative slope of their own, but each "
        f"one alone is imprecise. The forward premium is the interest differential under "
        f"covered interest parity, which has not held exactly since 2008."
    )


def fx_block(out: Path) -> str:
    """README markdown for the FX results (H1, H2)."""
    carry = pd.read_csv(out / "fx_carry.csv", index_col=0)
    fama = pd.read_csv(out / "fama.csv", index_col=0)
    series = pd.read_csv(out / "fx_carry_monthly.csv", index_col=0, parse_dates=True)
    meta = json.loads((out / "fx_meta.json").read_text(encoding="utf-8"))
    fig_dir = out / "figures"
    save_light_dark(lambda t: _growth_figure(series, t), fig_dir / "fx_carry_growth.png")
    save_light_dark(lambda t: _fama_figure(fama, t), fig_dir / "fama_slopes.png")

    table = carry.loc[["top_bottom x1", "rank x1", "dollar x1", "top_bottom x1 to 2008",
                       "top_bottom x1 from 2009"],
                      ["mean_ann", "vol_ann", "sharpe", "max_drawdown", "t", "p"]]  # fmt: skip
    table.index = ["HML_FX (headline)", "Rank weights", "Dollar factor", "HML_FX to 2008",
                   "HML_FX from 2009"]  # fmt: skip
    table.columns = ["Return a year", "Volatility", "Sharpe", "Worst drawdown", "t (NW)", "p"]
    pct = "{:.1%}"
    fmt = {"Return a year": pct, "Volatility": pct, "Worst drawdown": pct, "Sharpe": "{:.2f}",
           "t (NW)": "{:.2f}", "p": "{:.4f}"}  # fmt: skip
    fama_rows = ["pooled (fixed effects)", "pooled to 2008", "pooled from 2009", *CURRENCY_ORDER]
    fama_tab = fama.loc[fama_rows, ["slope", "stderr", "t_vs_one", "p_vs_one", "n"]]
    fama_tab.index = ["Pooled (headline)", "Pooled to 2008", "Pooled from 2009",
                      *CURRENCY_ORDER]  # fmt: skip
    fama_tab.columns = ["Slope", "Std. error", "t (slope = 1)", "p (slope = 1)", "Obs."]
    fama_tab["Obs."] = fama_tab["Obs."].astype(int).astype(str)
    return "\n\n".join(
        [
            "### FX carry and the forward-premium puzzle",
            "The carry portfolio is long the three currencies with the highest known interest "
            "differential against the dollar and short the three lowest, rebalanced at each "
            "month end. Its monthly excess return is\n\n"
            "$$rx_{t+1} = \\tfrac{1}{3}\\sum_{i \\in \\text{top}} "
            "(\\Delta q_{i,t+1} + d_{i,t}\\tau_t)"
            " - \\tfrac{1}{3}\\sum_{i \\in \\text{bottom}} "
            "(\\Delta q_{i,t+1} + d_{i,t}\\tau_t)$$\n\n"
            "where $q$ is the log dollar price of the currency, $d$ the rate differential and "
            "$\\tau$ the month's year fraction.",
            _carry_text(carry, meta),
            picture_md(
                "reports/pillar7/figures/fx_carry_growth.png",
                "Cumulative excess return of currency carry portfolios",
            ),  # fmt: skip
            md_table(table, fmt),
            "The Fama regression is $\\Delta q_{t+1} = a_i + b\\,fp_t + e_{t+1}$ with "
            "$fp_t = (i_t - i^*_t)\\tau_t$. Uncovered interest parity means $b = 1$.",
            _fama_text(fama),
            picture_md(
                "reports/pillar7/figures/fama_slopes.png",
                "Fama regression slopes by currency with 95% intervals",
            ),  # fmt: skip
            md_table(
                fama_tab,
                {
                    "Slope": "{:.2f}",
                    "Std. error": "{:.2f}",
                    "t (slope = 1)": "{:.2f}",
                    "p (slope = 1)": "{:.4f}",
                },
            ),  # fmt: skip
        ]
    )


BOND_LABELS = {"top_bottom": "Top - bottom by carry (headline)", "rank": "Rank weights"}
BOND_ORDER = ("UST2Y_TR", "UST3Y_TR", "UST5Y_TR", "UST7Y_TR", "UST10Y_TR", "UST20Y_TR",
              "UST30Y_TR")  # fmt: skip


def _bond_growth_figure(series: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ends: list[tuple[str, pd.Timestamp, float]] = []
    for i, col in enumerate(["top_bottom", "rank"]):
        x = series[col].dropna()
        wealth = (1.0 + x).cumprod()
        ax.plot(wealth.index, wealth.to_numpy(), color=t.series[i], lw=1.8 if i == 0 else 1.3)
        ends.append((col, wealth.index[-1], float(wealth.iloc[-1])))
    ends.sort(key=lambda e: -e[2])
    lo, hi = ax.get_ylim()
    gap = 0.05 * (hi - lo)  # labels at least 5% of the axis apart
    placed: list[float] = []
    for col, when, level in ends:
        y = level if not placed else min(level, placed[-1] - gap)
        placed.append(y)
        end_label(ax, when, y, BOND_LABELS[col], t)
    ax.set_ylim(min(lo, placed[-1] - gap), hi)
    ref_line(ax, y=1.0, t=t, color=t.baseline)
    ax.set_ylabel("Growth of 1")
    ax.set_xlim(series.index[0], series.index[-1] + pd.DateOffset(years=12))
    last_year = series.index[-1].year // 5 * 5
    first_year = (series.index[0].year + 4) // 5 * 5
    years = [pd.Timestamp(f"{y}-01-01") for y in range(first_year, last_year + 1, 5)]
    ax.set_xticks(matplotlib.dates.date2num(years))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    sub = "Excess return over fed funds after 2 bp costs, monthly rebalancing"
    chart_title(ax, "Treasury carry and roll-down, duration-neutral", sub, t)
    return fig


def _bond_positions_figure(pos: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = np.arange(len(pos))
    width = 0.38
    ax.bar(x - width / 2, pos["long"], width, color=t.series[0], label="Long")
    ax.bar(x + width / 2, pos["short"], width, color=t.series[1], label="Short")
    ax.set_xticks(x, [a.replace("UST", "").replace("_TR", "") for a in pos.index])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Share of the months it was eligible")
    ax.legend(loc="upper left", ncol=2, frameon=False, labelcolor=t.ink2)
    sub = "Share of months each maturity was held long or short (headline rule)"
    chart_title(ax, "Where the carry portfolio sits on the curve", sub, t)
    return fig


def _bond_text(bonds: pd.DataFrame, pos: pd.DataFrame, meta: dict[str, object]) -> str:
    h = "top_bottom x1"
    p = cell(bonds, h, "p")
    verdict = "below" if p < ALPHA else "not below"
    most_long = str(pos["long"].idxmax()).replace("UST", "").replace("_TR", "")
    most_short = str(pos["short"].idxmax()).replace("UST", "").replace("_TR", "")
    return (
        f"**H3, bond carry and roll-down.** The duration-neutral portfolio earned "
        f"{_pct(cell(bonds, h, 'mean_ann'), 2)} a year over fed funds after costs, with "
        f"volatility {_pct(cell(bonds, h, 'vol_ann'), 2)} and a Sharpe ratio of "
        f"{cell(bonds, h, 'sharpe'):.2f}, over {int(cell(bonds, h, 'months'))} months from "
        f"{int(cell(bonds, h, 'first'))} to {int(cell(bonds, h, 'last'))} (data through "
        f"{meta['data_through']}). Each leg has one year of duration, so the returns are "
        f"small in size; the Sharpe ratio is what to compare. The Newey-West t-statistic is "
        f"{cell(bonds, h, 't'):.2f}; the unadjusted p-value, {p:.4f}, is {verdict} 0.05. It "
        f"earned {_pct(cell(bonds, 'top_bottom x1 to 2008', 'mean_ann'), 2)} a year to 2008 "
        f"and {_pct(cell(bonds, 'top_bottom x1 from 2009', 'mean_ann'), 2)} after. Rank "
        f"weights earned {_pct(cell(bonds, 'rank x1', 'mean_ann'), 2)} (Sharpe "
        f"{cell(bonds, 'rank x1', 'sharpe'):.2f}). The {most_long} was the maturity most "
        f"often held long and the {most_short} the one most often short."
    )


def bonds_block(out: Path) -> str:
    """README markdown for the bond carry results (H3)."""
    bonds = pd.read_csv(out / "bond_carry.csv", index_col=0)
    series = pd.read_csv(out / "bond_carry_monthly.csv", index_col=0, parse_dates=True)
    pos = pd.read_csv(out / "bond_positions.csv", index_col=0).loc[list(BOND_ORDER)]
    meta = json.loads((out / "bond_meta.json").read_text(encoding="utf-8"))
    fig_dir = out / "figures"
    save_light_dark(lambda t: _bond_growth_figure(series, t), fig_dir / "bond_carry_growth.png")
    save_light_dark(lambda t: _bond_positions_figure(pos, t), fig_dir / "bond_positions.png")
    rows = ["top_bottom x1", "rank x1", "top_bottom x1 to 2008", "top_bottom x1 from 2009",
            "top_bottom x3"]  # fmt: skip
    table = bonds.loc[rows, ["mean_ann", "vol_ann", "sharpe", "max_drawdown", "t", "p"]]
    table.index = ["Top - bottom (headline)", "Rank weights", "Headline to 2008",
                   "Headline from 2009", "Headline at 3x costs"]  # fmt: skip
    table.columns = ["Return a year", "Volatility", "Sharpe", "Worst drawdown", "t (NW)", "p"]
    pct = "{:.2%}"
    fmt = {"Return a year": pct, "Volatility": pct, "Worst drawdown": pct, "Sharpe": "{:.2f}",
           "t (NW)": "{:.2f}", "p": "{:.4f}"}  # fmt: skip
    return "\n\n".join(
        [
            "### Treasury carry and roll-down",
            "At each month end every maturity $n$ is scored by its carry and roll-down over the "
            "next month if the curve does not move, per unit of duration (Koijen, Moskowitz, "
            "Pedersen and Vrugt 2018):\n\n"
            "$$\\frac{C_n}{D_n} = \\frac{(y_n - r_f)\\,h + D_{n-h}\\,(y_n - y_{n-h})}{D_n},"
            " \\quad h = \\tfrac{1}{12}.$$\n\n"
            "The portfolio is long the top three of the seven maturities and short the bottom "
            "three, each position sized $\\pm 1/(3 D_n)$ so each leg has a duration of one year "
            "and the whole has none.",
            _bond_text(bonds, pos, meta),
            picture_md(
                "reports/pillar7/figures/bond_carry_growth.png",
                "Cumulative excess return of the Treasury carry portfolio",
            ),  # fmt: skip
            md_table(table, fmt),
            picture_md(
                "reports/pillar7/figures/bond_positions.png",
                "Share of months each Treasury maturity was long or short",
            ),  # fmt: skip
        ]
    )


def section(out: Path) -> str:
    """The whole Pillar 7 README section, from whichever results exist so far."""
    parts = [
        "## Pillar 7: carry, the forward-premium puzzle and momentum",
        "Pre-registered in [docs/projects/pillar-7/PREREGISTRATION.md]"
        "(docs/projects/pillar-7/PREREGISTRATION.md) (tag `pillar7-preregistration`). Pillar 4 "
        "had already used these currencies and Treasury indices, so the full-history results "
        "below are not a fresh test; the clean test is the forward holdout from 2027-01-01, "
        "opened once, not before 2029-01-01. p-values in the tables below are unadjusted; "
        "the Holm-adjusted ones are in the summary.",
    ]
    if pillar7_holm.available(out):
        parts.append(summary_block(out))
    if (out / "fx_carry.csv").exists():
        parts.append(fx_block(out))
    if (out / "bond_carry.csv").exists():
        parts.append(bonds_block(out))
    if (out / "momentum.csv").exists():
        parts.append(momentum_block(out))
    return "\n\n".join(parts)


MOMENTUM_LABELS = {
    "xs_top_bottom": "Currency momentum (headline)",
    "xs_rank": "Currency momentum, rank weights",
    "xs_no_skip": "Currency momentum, no skip",
    "trend_all": "Trend, 16 series (headline)",
    "trend_fx": "Trend, currencies only",
    "trend_bonds": "Trend, Treasury indices only",
    "trend_always_long": "Same sizes, always long (exploratory)",
}


def _lines_figure(series: pd.DataFrame, cols: list[str], heading: str, sub: str,
                  t: Theme) -> plt.Figure:  # fmt: skip
    """Growth of 1 on a log scale, one line per column, end labels kept apart."""
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ends: list[tuple[str, pd.Timestamp, float]] = []
    for i, col in enumerate(cols):
        x = series[col].dropna()
        wealth = (1.0 + x).cumprod()
        ax.plot(wealth.index, wealth.to_numpy(), color=t.series[i], lw=1.8 if i == 0 else 1.2)
        ends.append((col, wealth.index[-1], float(wealth.iloc[-1])))
    ax.set_yscale("log")
    ends.sort(key=lambda e: -e[2])
    lo, hi = ax.get_ylim()
    step = (hi / lo) ** 0.045  # labels at least 4.5% of the log axis apart
    placed: list[float] = []
    for col, when, level in ends:
        y = level if not placed else min(level, placed[-1] / step)
        placed.append(y)
        end_label(ax, when, y, MOMENTUM_LABELS[col], t)
    ax.set_ylim(min(lo, placed[-1] / step), hi)
    lo, hi = ax.get_ylim()
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8] if hi < 10 else [0.25, 0.5, 1, 2, 4, 8, 16,
                                                               32, 64, 128, 256]  # fmt: skip
    ax.set_yticks([v for v in ticks if lo <= v <= hi])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ref_line(ax, y=1.0, t=t, color=t.baseline)
    ax.set_ylabel("Growth of 1 (log scale)")
    valid = series[cols].dropna(how="all").index
    first, last = pd.Timestamp(valid[0]), pd.Timestamp(valid[-1])
    ax.set_xlim(matplotlib.dates.date2num(first),
                matplotlib.dates.date2num(last + pd.DateOffset(years=12)))  # fmt: skip
    years = [pd.Timestamp(f"{y}-01-01")
             for y in range((first.year + 4) // 5 * 5, last.year // 5 * 5 + 1, 5)]  # fmt: skip
    ax.set_xticks(matplotlib.dates.date2num(years))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    chart_title(ax, heading, sub, t)
    return fig


def _momentum_text(mom: pd.DataFrame, meta: dict[str, object]) -> str:
    def line(row: str, label: str) -> str:
        p = cell(mom, row, "p")
        verdict = "below" if p < ALPHA else "not below"
        return (
            f"{label} earned {_pct(cell(mom, row, 'mean_ann'))} a year after costs, with "
            f"volatility {_pct(cell(mom, row, 'vol_ann'))} and a Sharpe ratio of "
            f"{cell(mom, row, 'sharpe'):.2f}, over {int(cell(mom, row, 'months'))} months from "
            f"{int(cell(mom, row, 'first'))} to {int(cell(mom, row, 'last'))}. The Newey-West "
            f"t-statistic is {cell(mom, row, 't'):.2f}; the unadjusted p-value, {_p(p)}, is "
            f"{verdict} 0.05."
        )

    capped, held = int(str(meta["trend_capped_decisions"])), int(str(meta["trend_decisions_held"]))
    return (
        f"**H4a, cross-sectional currency momentum.** "
        f"{line('xs_top_bottom x1', 'The portfolio')} Without the skip month it earned "
        f"{_pct(cell(mom, 'xs_no_skip x1', 'mean_ann'))} a year.\n\n"
        f"**H4b, volatility-scaled trend** (partly a replication: Pillar 4 already ran "
        f"single-asset trend rules on most of these series, against buy-and-hold). "
        f"{line('trend_all x1', 'The portfolio')} "
        f"Currencies alone earned {_pct(cell(mom, 'trend_fx x1', 'mean_ann'))} a year (Sharpe "
        f"{cell(mom, 'trend_fx x1', 'sharpe'):.2f}); Treasury indices alone "
        f"{_pct(cell(mom, 'trend_bonds x1', 'mean_ann'))} (Sharpe "
        f"{cell(mom, 'trend_bonds x1', 'sharpe'):.2f}). Data through {meta['data_through']}."
        f"\n\nThree facts shape this result. First, the leverage cap of 4 scaled the portfolio "
        f"down at {capped} of {held} decisions: without it the median gross weight would have "
        f"been {float(str(meta['trend_uncapped_gross_median'])):.1f}, so in practice the "
        f"portfolio runs at a gross weight of 4. Second, low-volatility Treasury indices get "
        f"the largest weights: on average {_pct(float(str(meta['trend_bond_share_of_gross'])), 0)} "
        f"of the gross weight sat in them. Third, the return came mostly before 2009: "
        f"{_pct(cell(mom, 'trend_all x1 to 2008', 'mean_ann'))} a year to 2008 and "
        f"{_pct(cell(mom, 'trend_all x1 from 2009', 'mean_ann'))} from 2009 (t "
        f"{cell(mom, 'trend_all x1 from 2009', 't'):.2f}), using the registered split at "
        f"2008-12-31. The rule and the cap "
        f"were fixed in advance and are reported as run.\n\n"
        f"*Exploratory, not pre-registered.* A trend rule can earn an asset's own premium "
        f"just by being long most of the time. Holding the same position sizes always long "
        f"earned {_pct(cell(mom, 'trend_always_long x1', 'mean_ann'))} a year (Sharpe "
        f"{cell(mom, 'trend_always_long x1', 'sharpe'):.2f}), against "
        f"{_pct(cell(mom, 'trend_all x1', 'mean_ann'))} for the trend rule. The difference is "
        f"what the timing added, before any allowance for having looked at it."
    )


def momentum_block(out: Path) -> str:
    """README markdown for the momentum results (H4a, H4b)."""
    mom = pd.read_csv(out / "momentum.csv", index_col=0)
    series = pd.read_csv(out / "momentum_monthly.csv", index_col=0, parse_dates=True)
    meta = json.loads((out / "momentum_meta.json").read_text(encoding="utf-8"))
    fig_dir = out / "figures"
    xs_cols = ["xs_top_bottom", "xs_rank", "xs_no_skip"]
    tr_cols = ["trend_all", "trend_fx", "trend_bonds", "trend_always_long"]
    save_light_dark(lambda t: _lines_figure(
        series, xs_cols, "Cross-sectional currency momentum",
        "Excess return over USD cash after 1 bp costs, monthly rebalancing", t),
        fig_dir / "fx_momentum_growth.png")  # fmt: skip
    save_light_dark(lambda t: _lines_figure(
        series, tr_cols, "Volatility-scaled trend", "40% volatility per asset over N, "
        "gross leverage capped at 4, after costs", t),
        fig_dir / "trend_growth.png")  # fmt: skip
    rows = [f"{c} x1" for c in (*xs_cols, *tr_cols)]
    table = mom.loc[rows, ["mean_ann", "vol_ann", "sharpe", "max_drawdown", "t", "p"]]
    table.index = [MOMENTUM_LABELS[c] for c in (*xs_cols, *tr_cols)]
    table.columns = ["Return a year", "Volatility", "Sharpe", "Worst drawdown", "t (NW)", "p"]
    pct = "{:.1%}"
    fmt = {"Return a year": pct, "Volatility": pct, "Worst drawdown": pct, "Sharpe": "{:.2f}",
           "t (NW)": "{:.2f}", "p": "{:.4f}"}  # fmt: skip
    return "\n\n".join(
        [
            "### Momentum",
            "Cross-sectional momentum ranks the nine currencies on their excess return from "
            "twelve month ends ago to one month end ago and holds the top three against the "
            "bottom three. The trend portfolio (Moskowitz, Ooi and Pedersen 2012) holds each of up "
            "to sixteen series long or short by the sign of its 12-month excess return, with "
            "weight\n\n"
            "$$w_{i,t} = \\operatorname{sign}(r_{i,t-12:t})\\,"
            "\\frac{0.40}{N_t\\,\\hat\\sigma_{i,t}},$$"
            "\n\nwhere $\\hat\\sigma$ is an exponentially weighted volatility of daily excess "
            "returns (centre of mass 60 days).",
            _momentum_text(mom, meta),
            picture_md(
                "reports/pillar7/figures/fx_momentum_growth.png",
                "Cumulative excess return of currency momentum portfolios",
            ),  # fmt: skip
            picture_md(
                "reports/pillar7/figures/trend_growth.png",
                "Cumulative excess return of volatility-scaled trend portfolios",
            ),  # fmt: skip
            md_table(table, fmt),
        ]
    )


# Say "mostly timing" only when holding the same sizes always long earned under half the rule's
# return, so timing added more than owning the assets did.
TIMING_SHARE = 0.5


def _disclosures(out: Path) -> str:
    """The four caveats every Pillar 7 reader needs, with their numbers read from the results."""
    mom = pd.read_csv(out / "momentum.csv", index_col=0)
    meta = json.loads((out / "momentum_meta.json").read_text(encoding="utf-8"))
    capped, held = int(str(meta["trend_capped_decisions"])), int(str(meta["trend_decisions_held"]))
    share = float(str(meta["trend_bond_share_of_gross"]))
    long_only = cell(mom, "trend_always_long x1", "mean_ann")
    trend = cell(mom, "trend_all x1", "mean_ann")
    timing = (", so most of H4b's return came from timing rather than from owning the assets."
              if long_only < TIMING_SHARE * trend else ".")  # fmt: skip
    return "\n".join(
        [
            "- **Prior use of the data.** Pillar 4 had already run its single-asset timing rules, "
            "including 12-month time-series momentum, on the nine currencies and four of the "
            "Treasury indices, and its currency trials earned carry on every position. So these "
            "full-history results are not a fresh test, and H4b is largely a replication of "
            "Pillar 4 on overlapping data.",
            "- **Forward rates are approximated.** No public forward-rate data exists, so the "
            "forward premium is taken to be the interest differential (covered interest parity). "
            "CIP has not held exactly since 2008 (Du, Tepper and Verdelhan 2018), so H1, H2 and "
            "the currency legs of H4a and H4b, which earn carry at those rates, rest on an "
            "approximation.",
            f"- **The H4b leverage cap.** The registered rule targets 40% "
            f"volatility per asset over $N$; the engine's gross limit of 4 scaled it down at "
            f"{capped} of {held} decisions (median uncapped gross "
            f"{float(str(meta['trend_uncapped_gross_median'])):.1f}). In practice H4b is a gross-4 "
            f"portfolio with {_pct(share, 0)} of its gross weight in Treasury indices. Holding the "
            f"same sizes always long (exploratory, not registered) earned "
            f"{_pct(long_only)} a year against {_pct(trend)} for the rule{timing}",
            "- **Before and after 2009.** Each headline estimate split at 2008-12-31, reported "
            "with no decision attached (pre-registration section 4):",
        ]
    )


def summary_block(out: Path) -> str:
    """Results summary: the Holm table, the split, the disclosures and the holdout date."""
    table = pillar7_holm.holm_table(out)
    return "\n\n".join(
        [
            "### Summary and the Holm adjustment",
            "Each test rejects when its Holm-adjusted p-value is below 0.05, adjusting across all "
            "five (pre-registration section 6). With $m = 5$ p-values sorted so that "
            "$p_{(1)} \\le \\dots \\le p_{(5)}$, the adjusted value is\n\n"
            "$$\\tilde p_{(i)} = \\min\\Big(1,\\ \\max_{j \\le i}\\,(m - j + 1)\\,p_{(j)}\\Big).$$",
            pillar7_holm.summary_text(table),
            pillar7_holm.holm_md(table),
            "**Read with these disclosures.**",
            _disclosures(out),
            pillar7_holm.split_md(table),
            "**The forward holdout.** Every return from the first decision on or after 2027-01-01 "
            "is held back. It will be opened once, not before 2029-01-01, in a commit tagged "
            "`pillar7-holdout-opened`, and reported unchanged as a sign check on each headline "
            "test, whatever it shows.",
        ]
    )


def run(settings: Settings) -> dict[str, object]:
    """Rebuild the Pillar 7 README section from reports/pillar7 and save the Holm table."""
    out: Path = settings.root / "reports" / "pillar7"
    table = pillar7_holm.holm_table(out)
    table.to_csv(out / "holm.csv", float_format="%.6g")
    inject_file(settings.root / "README.md", "PILLAR7-SECTION", section(out))
    log.info("pillar 7 write-up rebuilt from %s", out)
    return {"holm": table}


STUDY_NAME = "pillar7"  # `qrf study pillar7` (studies/registry.py)
