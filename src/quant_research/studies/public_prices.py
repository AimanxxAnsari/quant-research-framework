"""The public price series (ADR-0017): what they hold and how they behave.

    uv run qrf study prices

Reads the price table built from public observations, writes a chart of the total-return
indices and a summary table, and fills the README's PUBLIC_PRICES block. The data are live
(FRED), so the block states its data-through date.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.data import access  # noqa: E402
from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, legend_top, picture_md, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402


def common_start(px: pd.DataFrame) -> pd.Timestamp:
    """First day on which every column has a price."""
    return max(pd.Timestamp(str(px[c].dropna().index[0])) for c in px.columns)


def summary(settings: Settings, since: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return, volatility and worst day per series, from its own start or from ``since``."""
    specs = settings.instruments()["public_prices"]
    px = access.prices(settings, list(specs), field="close")
    rows = {}
    for t, spec in specs.items():
        p = px[t].dropna() if since is None else px.loc[since:, t].dropna()
        r = np.log(p).diff().dropna()
        years = (p.index[-1] - p.index[0]).days / 365.25
        rows[t] = {
            "series": spec["name"],
            "from": f"{p.index[0]:%Y-%m-%d}",
            "days": len(p),
            "annual return": (p.iloc[-1] / p.iloc[0]) ** (1 / years) - 1,
            "annual volatility": r.std() * np.sqrt(252),
            "worst day": np.expm1(r.min()),
        }
    return pd.DataFrame(rows).T


def _ladder(tab: pd.DataFrame, since: int) -> str:
    """Whether return and volatility rise with maturity, from a table on one common window
    (rows in maturity order, as configured)."""
    b = tab.loc[[i for i in tab.index if str(i).startswith("UST")]]
    up = {c: bool(np.all(np.diff(b[c].astype(float).to_numpy()) > 0))
          for c in ("annual return", "annual volatility")}  # fmt: skip
    if all(up.values()):
        return (f"Since {since}, when every index has data, return and volatility both rise "
                "with maturity.")  # fmt: skip
    if up["annual volatility"]:
        return (f"Since {since}, when every index has data, volatility rises with maturity; "
                "return does not rise at every step.")  # fmt: skip
    return f"Since {since}, return and volatility do not line up with maturity."


def _figure(px: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    bonds = [str(c) for c in px.columns if str(c).startswith("UST")]
    start = common_start(px[bonds])
    for i, c in enumerate(bonds):
        p = px.loc[start:, c].dropna()
        ax.plot(p.index, 100 * p / p.iloc[0], color=t.series[i], lw=1.3, label=c)
    ax.set_yscale("log")
    ax.set_ylabel(f"growth of 100 since {start.year}")
    chart_title(ax, "Treasury par-bond total-return indices",
                "built from constant-maturity yields (H.15, public domain)", t)  # fmt: skip
    legend_top(ax, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def run(settings: Settings) -> str:
    out = settings.root / "reports" / "prices" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    specs = settings.instruments()["public_prices"]
    px = access.prices(settings, list(specs), field="close")
    save_light_dark(lambda t: _figure(px, t), out / "public_prices.png")
    tab = summary(settings)
    since = common_start(px)
    common = summary(settings, since)
    through = px.index.max()
    pct = {c: "{:.1%}" for c in ("annual return", "annual volatility", "worst day")}
    b = tab.loc["UST10Y_TR"]
    block = f"""
Data through {through:%Y-%m-%d}. Regenerate with `uv run qrf study prices`; the numbers change
as new data arrive, and reproduce with your own free FRED key.

Each Treasury index buys a par bond at yesterday's constant-maturity yield and reprices it
exactly at today's yield, $R_t = c\\,\\Delta t + P(y_t; c, M - \\Delta t) - 1$ with $c = y_{{t-1}}$,
so a day with no yield change earns only the carry. These are indices, not traded instruments:
no bid-ask spread and no roll-down.

{picture_md("reports/prices/figures/public_prices.png", "Treasury total-return indices")}

{md_table(tab.rename_axis("ticker"), pct)}

- The 10-year index returned {b["annual return"]:.1%} a year since {b["from"][:4]} with
  {b["annual volatility"]:.1%} volatility. {_ladder(common, since.year)}
"""
    inject_file(settings.root / "README.md", "PUBLIC_PRICES", block)
    return block


STUDY_NAME = "prices"  # `qrf study prices` (studies/registry.py)
