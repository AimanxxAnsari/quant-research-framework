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
from quant_research.futures.curve import (  # noqa: E402
    convenience_yield,
    roll_yield,
    short_factor,
    storage_regression,
)
from quant_research.futures.roll import Continuous, continuous, reconcile  # noqa: E402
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
ROLL_FIG = "reports/futures/figures/roll.png"
CARRY_FIG = "reports/futures/figures/carry.png"
RATE = 0.03  # flat continuously compounded rate for the convenience yield (simulation only)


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


def _roll_figure(c: Continuous, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    tab = c.table
    ax.plot(
        tab.index, tab["unadjusted"], color=t.muted, lw=1.0, label="unadjusted (jumps at rolls)"
    )
    ax.plot(tab.index, tab["panama"], color=t.series[0], lw=1.4, label="Panama back-adjusted")
    ax.plot(
        tab.index, tab["ratio"], color=t.series[1], lw=1.4, ls="--", label="ratio back-adjusted"
    )
    ax.set_ylabel("price")
    legend_top(ax, 1, t, loc="upper left")
    chart_title(ax, "One contract rolled every month, three ways to stitch it",
                f"simulated crude-like front month, rolled {c.days_before} business days "
                "before expiry; adjusted series end at today's price", t)  # fmt: skip
    fig.tight_layout()
    return fig


def _carry_figure(cy: pd.Series, log_inv: pd.Series, gas_ry: pd.Series, t: Theme) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    weekly = pd.concat([cy.rename("cy"), log_inv.rename("inv")], axis=1).dropna().iloc[::5]
    a1.scatter(weekly["cy"], np.exp(weekly["inv"]), s=6, color=t.series[0], alpha=0.5)
    a1.set(xlabel="implied convenience yield (annual)", ylabel="inventory (index)")
    chart_title(a1, "Crude-like: low stocks, high convenience yield",
                "contracts 2 and 3, weekly sample, simulated", t)  # fmt: skip
    by_month = gas_ry.groupby(pd.DatetimeIndex(gas_ry.index).month).median()
    colours = [t.series[1] if v > 0 else t.muted for v in by_month]
    a2.bar(by_month.index, by_month.to_numpy(), color=colours)
    a2.axhline(0, color=t.baseline, lw=1)
    a2.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    a2.set(xlabel="calendar month", ylabel="median roll yield (annual)")
    chart_title(a2, "Gas-like: the roll yield follows the season",
                "front to second contract, median by month, simulated", t)  # fmt: skip
    fig.tight_layout(w_pad=3)
    return fig


def run(settings: Settings) -> str:
    crude = simulate_market(CRUDE)
    gas = simulate_market(MarketSpec("NG", GAS.params, GAS.season, start=date(2024, 6, 3),
                                     end=date(2024, 6, 3), spot0=GAS.spot0))  # fmt: skip
    save_light_dark(lambda t: _figure(crude, gas, t), settings.root / FIG)
    roll = continuous(crude.futures, position=1, days_before=5)
    save_light_dark(lambda t: _roll_figure(roll, t), settings.root / ROLL_FIG)
    gaps = reconcile(roll)
    tab = roll.table
    pnl = float(tab["pnl"].iloc[1:].sum())
    spot_move = float(tab["unadjusted"].iloc[-1] - tab["unadjusted"].iloc[0])
    roll_part = spot_move - pnl
    n_rolls = int(tab["roll"].sum())
    log_inv = np.log(crude.states["inventory"])
    cy = convenience_yield(crude.futures, RATE, near=2, far=3)
    chi_hat = short_factor(crude.futures, CRUDE.params, near=2, far=3)
    chi_err = float(np.max(np.abs(chi_hat - crude.states.loc[chi_hat.index, "chi"])))
    fit = storage_regression(log_inv, chi_hat)
    cy_fit = storage_regression(log_inv, cy)
    gas_year = simulate_market(MarketSpec("NG", GAS.params, GAS.season, start=date(2015, 1, 2),
                                          end=date(2024, 12, 31), spot0=GAS.spot0))  # fmt: skip
    gas_ry = roll_yield(gas_year.futures)
    months = pd.DatetimeIndex(gas_ry.index).month
    gas_month = gas_ry.groupby(months).median()
    lo_m, hi_m = int(str(gas_month.idxmin())), int(str(gas_month.idxmax()))
    within = float(((gas_ry - gas_ry.groupby(months).transform("mean")) ** 2).sum())
    season_share = 1.0 - within / float(((gas_ry - gas_ry.mean()) ** 2).sum())
    save_light_dark(lambda t: _carry_figure(cy, log_inv, gas_ry, t), settings.root / CARRY_FIG)
    way = "understates" if roll_part < 0 else "overstates"
    panama_min = float(tab["panama"].min())
    neg = (f" The Panama series falls to {panama_min:.2f}, below zero, so its percentage changes "
           "mean nothing; returns come from the ratio series or the return index."
           if panama_min <= 0 else "")  # fmt: skip
    pan_txt = "exactly" if gaps["panama_vs_pnl"] == 0 else f"to within {gaps['panama_vs_pnl']:.1e}"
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

### Rolling and back-adjustment

{picture_md(ROLL_FIG, "continuous futures series")}

- Holding the front month and rolling {roll.days_before} business days before expiry takes
  {n_rolls} rolls. One contract held throughout earns {pnl:+.2f} per unit; the unadjusted
  price moves {spot_move:+.2f}. The difference, {roll_part:+.2f}, is the sum of the price gaps at
  the rolls, so the unadjusted price {way} what a holder earned by {abs(roll_part):.2f}.{neg}
- Reconciliation (the Pillar 3 check): the Panama series changes by the summed contract P&L
  {pan_txt}, and the ratio-adjusted series matches the return index to within
  {gaps["ratio_vs_index"]:.1e}.

### Carry, convenience yield and the theory of storage

{picture_md(CARRY_FIG, "convenience yield and seasonal roll yield")}

- Cost of carry, $F_2 = F_1 e^{{(r - y)(\\tau_2 - \\tau_1)}}$, gives the implied convenience yield
  $y$ (net of storage, with a flat {RATE:.0%} rate). On the crude-like market, regressing log
  inventory on it gives a slope of {cy_fit.slope:.3f} ($R^2$ {cy_fit.r2:.2f}): low stocks, high
  convenience yield, as the theory of storage says.
- Inverting the model on one spread recovers the short-term factor to within {chi_err:.1e}, and
  the storage link comes back as {fit.slope:.3f} (standard error {fit.stderr:.3f}) against the
  {-CRUDE.storage_beta:.1f} built into the simulation.
- On the gas-like market the median front roll yield runs from {gas_month.min():+.1%} (month
  {lo_m}) to {gas_month.max():+.1%} (month {hi_m}) a year, and the calendar month alone explains
  {season_share:.0%} of its variance.
"""
    inject_file(settings.root / "README.md", "FUTURES", block)
    return block
