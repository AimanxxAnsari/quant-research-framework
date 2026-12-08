"""Pillar 3 study: the simulated futures market, shown as curves (ADR-0021).

    uv run qrf study futures

Everything here is simulated with fixed seeds, so the numbers reproduce exactly. Writes
``reports/futures/figures/`` and fills the README's FUTURES block.
"""

from __future__ import annotations

from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.futures.simulate import (  # noqa: E402
    CRUDE,
    GAS,
    MarketSpec,
    SimulatedMarket,
    simulate_market,
)
from quant_research.plotting import Theme, legend_top, picture_md, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file  # noqa: E402

FIG = "reports/futures/figures/curves.png"


def _slope(m: SimulatedMarket) -> pd.Series:
    """Log price of contract 12 minus contract 1, per day: above 0 is contango."""
    f = m.futures
    first = f[f["position"] == 1].set_index("date")["price"]
    last = f[f["position"] == 12].set_index("date")["price"]
    return pd.Series(np.log((last / first).to_numpy()), index=first.index)


def _curve(m: SimulatedMarket, d: pd.Timestamp) -> pd.DataFrame:
    return m.futures[m.futures["date"] == d].sort_values("position")


def _figure(crude: SimulatedMarket, gas: SimulatedMarket, t: Theme) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    slope = _slope(crude)
    for d, label, colour in ((slope.idxmin(), "most backwardated day", t.series[0]),
                             (slope.idxmax(), "most contango day", t.series[1])):  # fmt: skip
        c = _curve(crude, pd.Timestamp(str(d)))
        a1.plot(c["position"], c["price"], "o-", color=colour, ms=4,
                label=f"{label} ({d:%Y-%m-%d})")  # fmt: skip
    a1.set(xlabel="contract position (1 = front month)", ylabel="price")
    legend_top(a1, 1, t, loc="center right")
    chart_title(a1, "Crude-like market: backwardation and contango",
                "simulated Schwartz-Smith curves, 12 monthly contracts", t)  # fmt: skip
    g = _curve(gas, gas.futures["date"].iloc[0])
    a2.plot(g["delivery"], g["price"], "o-", color=t.series[2], ms=4)
    a2.set(xlabel="delivery month", ylabel="price")
    a2.tick_params(axis="x", rotation=30)
    chart_title(a2, "Gas-like market: a winter premium",
                f"simulated curve on {gas.futures['date'].iloc[0]:%Y-%m-%d}", t)  # fmt: skip
    fig.tight_layout(w_pad=3)
    return fig


def run(settings: Settings) -> str:
    crude = simulate_market(CRUDE)
    gas = simulate_market(MarketSpec("NG", GAS.params, GAS.season, start=date(2024, 6, 3),
                                     end=date(2024, 6, 3), spot0=GAS.spot0))  # fmt: skip
    save_light_dark(lambda t: _figure(crude, gas, t), settings.root / FIG)
    slope = _slope(crude)
    share_back = float((slope < 0).mean())
    slope_chi = float(np.corrcoef(slope.to_numpy(), crude.states.loc[slope.index, "chi"])[0, 1])
    corr = float(np.corrcoef(crude.states["chi"], np.log(crude.states["inventory"]))[0, 1])
    block = f"""
Simulated, with fixed seeds, so these numbers reproduce exactly: regenerate with
`uv run qrf study futures`. No real futures prices are used (ADR-0020, ADR-0021).

{picture_md(FIG, "simulated futures curves")}

- The crude-like market ({crude.states.index[0]:%Y} to {crude.states.index[-1]:%Y}, Schwartz and
  Smith's crude oil parameters) is backwardated on {share_back:.0%} of days. In this model the
  12-month curve slope is set almost entirely by the short-term factor (correlation
  {slope_chi:.2f}): a high short-term factor, a tight market, means backwardation.
- Simulated inventories are low when the market is tight: correlation {corr:.2f} between the
  short-term factor and log inventory, by construction (the storage link the lab will test).
"""
    inject_file(settings.root / "README.md", "FUTURES", block)
    return block
