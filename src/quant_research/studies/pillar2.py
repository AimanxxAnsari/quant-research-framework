"""Pillar 2 study: return distributions, volatility estimators, non-synchronous data,
random-walk tests and cross-asset correlation, on public data only (ADR-0017).

Assets: the Treasury par-bond total-return indices, Brent spot and the H.10 exchange rates.
The range-based volatility estimators need daily highs and lows, which public data do not
give, so they are compared on synthetic bars with a known volatility.

Writes figures to ``reports/pillar2/figures/`` and a Markdown block into README.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from quant_research.data import access  # noqa: E402
from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import (  # noqa: E402
    Theme,
    diverging_cmap,
    picture_md,
    save_light_dark,
)
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import cell, inject_file, md_table  # noqa: E402
from quant_research.stats import dependence as dep  # noqa: E402
from quant_research.stats import distribution  # noqa: E402
from quant_research.stats import random_walk as rw  # noqa: E402
from quant_research.stats import returns as ret  # noqa: E402
from quant_research.stats import volatility as vol  # noqa: E402

BONDS = {"UST2Y_TR": "UST 2Y", "UST5Y_TR": "UST 5Y", "UST10Y_TR": "UST 10Y", "UST30Y_TR": "UST 30Y"}
OIL = {"BRENT": "Brent"}
FX = {"DEXUSEU": "EUR", "DEXJPUS": "JPY", "DEXUSUK": "GBP", "DEXUSAL": "AUD",
      "DEXCAUS": "CAD", "DEXSZUS": "CHF"}  # fmt: skip
SEED = 20261207


def _prices(settings: Settings) -> pd.DataFrame:
    """Daily price levels, one column per asset, named by its short label."""
    px = access.prices(settings, [*BONDS, *OIL]).rename(columns={**BONDS, **OIL})
    fx = access.fx_usd_per_foreign(settings, list(FX)).rename(columns=FX)
    return pd.concat([px, fx], axis=1)


def _fig_path(out: Path, name: str) -> Path:
    (out / "figures").mkdir(parents=True, exist_ok=True)
    return out / "figures" / name


def distributions(settings: Settings) -> pd.DataFrame:
    px = _prices(settings)
    rows = {c: distribution.describe(ret.log_returns(px[c].dropna())) for c in px}
    y10 = access.series(settings, ["DGS10"])["DGS10"].dropna()
    rows["UST 10Y yield change"] = distribution.describe(y10.diff().iloc[1:] / 100)
    df = pd.DataFrame(rows).T
    out = pd.DataFrame(
        {
            "years": (df["n"] / 252).round(1),
            "ann. vol": df["vol_ann"],
            "skew": df["skew"],
            "excess kurtosis": df["excess_kurtosis"],
            "4-sd days per 100k": df["freq_beyond_4sd"] * 1e5,
            "normal: per 100k": df["normal_freq_beyond_4sd"] * 1e5,
        }
    )
    out.index.name = "series"
    return out


TRUE_VOL, OVERNIGHT_SHARE, STEPS, DAYS = 0.20, 0.25, 78, 2520
VOL_FMT = {"mean ann. vol": "{:.1%}", "bias vs true": "{:+.1%}", "RMSE of log ratio": "{:.3f}"}


def synthetic_bars(seed: int = SEED) -> pd.DataFrame:
    """Daily OHLC from a driftless log random walk with a known volatility: a quarter of each
    day's variance arrives overnight (close to open), the rest over 78 five-minute steps;
    high and low are the extremes of those steps."""
    rng = np.random.default_rng(seed)
    dvar = TRUE_VOL**2 / 252
    gap = rng.normal(0, np.sqrt(OVERNIGHT_SHARE * dvar), DAYS)
    steps = rng.normal(0, np.sqrt((1 - OVERNIGHT_SHARE) * dvar / STEPS), (DAYS, STEPS))
    o, h, lo, c = (np.empty(DAYS) for _ in range(4))
    last = 0.0
    for d in range(DAYS):
        path = last + gap[d] + np.concatenate([[0.0], np.cumsum(steps[d])])
        o[d], c[d], h[d], lo[d] = path[0], path[-1], path.max(), path.min()
        last = c[d]
    idx = pd.bdate_range("2000-01-03", periods=DAYS)
    return pd.DataFrame({"open": np.exp(o), "high": np.exp(h), "low": np.exp(lo),
                         "close": np.exp(c)}, index=idx)  # fmt: skip


def vol_estimators(out: Path) -> pd.DataFrame:
    est = vol.all_estimators(synthetic_bars(), window=21).dropna()
    rows = {}
    for name in est.columns:
        e = est[name]
        rows[name] = {
            "mean ann. vol": float(e.mean()),
            "bias vs true": float(e.mean() / TRUE_VOL - 1),
            "RMSE of log ratio": float(np.sqrt((np.log(e / TRUE_VOL) ** 2).mean())),
        }
    res = pd.DataFrame(rows).T
    res.index.name = f"estimator (21-day, true vol {TRUE_VOL:.0%})"

    cols = {"close_to_close": "close-to-close", "parkinson": "Parkinson",
            "yang_zhang": "Yang-Zhang", "ewma": "EWMA"}  # fmt: skip
    sample = est[list(cols)].iloc[:504:5]  # two years, weekly, for legibility

    def draw(t: Theme):
        fig, ax = plt.subplots(figsize=(10, 4.0))
        for i, (c, label) in enumerate(cols.items()):
            ax.plot(sample.index, sample[c], color=t.series[i], label=label, lw=1.6)
        ax.axhline(TRUE_VOL, color=t.ink, lw=1.0, ls="--")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylim(0, TRUE_VOL * 1.8)
        ax.set_xticks([])
        ax.set_xlabel("two simulated years, sampled weekly")
        ax.legend(loc="upper left", ncol=4, labelcolor=t.ink2, frameon=False)
        chart_title(ax, "Four estimators, one known volatility",
                    f"synthetic bars, true vol {TRUE_VOL:.0%} (dashed), "
                    f"{OVERNIGHT_SHARE:.0%} of variance overnight", t)  # fmt: skip
        return fig

    save_light_dark(draw, _fig_path(out, "vol_estimators_synthetic.png"))
    return res


LEAD = "UST 10Y"  # Treasury yields are read at about 3:30 pm New York
CONTROL = "UST 30Y"  # read at the same time: no lag expected


def nonsynchronous(settings: Settings, out: Path) -> tuple[pd.DataFrame, str]:
    px = _prices(settings)
    daily = ret.log_returns(px).dropna()
    weekly = ret.log_returns(ret.resample_prices(px)).dropna()
    rows = {}
    for col in [CONTROL, *FX.values(), "Brent"]:
        ll = dep.lead_lag_corr(daily[LEAD], daily[col], range(-1, 2))
        rows[col] = {
            "daily corr": ll[0],
            f"corr({LEAD}_t, X_t+1)": ll[1],
            f"corr({LEAD}_t, X_t-1)": ll[-1],
            "lag-corrected daily": dep.sum_of_lags_corr(daily[LEAD], daily[col], 1),
            "weekly corr": float(weekly[LEAD].corr(weekly[col])),
            "days": float(len(daily)),
        }
    res = pd.DataFrame(rows).T
    res.index.name = f"{LEAD} (about 3:30 pm) vs"
    fxs = res.loc[list(FX.values())]
    pick = str(fxs[f"corr({LEAD}_t, X_t+1)"].abs().idxmax())
    ll = dep.lead_lag_corr(daily[LEAD], daily[pick], range(-3, 4))

    def draw(t: Theme):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        colors = [t.series[0] if k in (0, 1) else t.muted for k in ll.index]
        ax.bar(ll.index, ll.to_numpy(dtype=float), width=0.45, color=colors)
        ax.axhline(0, color=t.baseline, lw=1)
        top, bottom = float(ll.max()), float(ll.min())
        ax.set_ylim(min(bottom * 1.3, 0), max(top * 1.3, 0.05))
        for k in (0, 1):
            dy = 4 if ll[k] >= 0 else -12
            ax.annotate(f"{ll[k]:.2f}", (k, ll[k]), xytext=(0, dy), textcoords="offset points",
                        ha="center", fontsize=9, color=t.ink)  # fmt: skip
        ax.set_xticks(list(ll.index), [f"{k:+d}" if k else "0 (same day)" for k in ll.index])
        ax.set(xlabel=f"lag k in days: correlation of {LEAD} on day t with {pick} on day t+k",
               ylabel="correlation")  # fmt: skip
        chart_title(ax, f"{LEAD} bond returns against {pick}/USD, by lag",
                    "FX is fixed at noon New York; Treasury yields are read at about 3:30 pm",
                    t)  # fmt: skip
        return fig

    save_light_dark(draw, _fig_path(out, "bond_fx_lead_lag.png"))
    return res, pick


def variance_ratios(settings: Settings) -> tuple[pd.DataFrame, int]:
    rets = ret.log_returns(ret.resample_prices(_prices(settings)))
    qs = [2, 4, 8, 16]
    records = []
    for name in rets:
        r = rets[name].dropna()
        for q in qs:
            v = rw.variance_ratio(r, q)
            records.append((name, q, v.vr, v.z_star, v.p_value))
    df = pd.DataFrame(records, columns=["series", "q", "vr", "z_star", "p"])
    # Holm correction across every test run.
    order = np.argsort(df["p"].to_numpy())
    m = len(df)
    adj = np.maximum.accumulate(df["p"].to_numpy()[order] * (m - np.arange(m)))
    df.loc[df.index[order], "p_holm"] = np.minimum(adj, 1)
    table = df.pivot(index="series", columns="q", values="vr").loc[list(rets.columns)]
    flags = df.pivot(index="series", columns="q", values="p_holm").loc[table.index]
    shown = table.copy().astype(object)
    for q in qs:
        shown[q] = [
            f"{v:.2f}" + (" (sig.)" if p < 0.05 else "")
            for v, p in zip(table[q], flags[q], strict=True)
        ]
    shown.columns = [f"VR({q})" for q in qs]
    shown.index.name = "weekly log returns"
    return shown, m


def hurst(settings: Settings) -> pd.DataFrame:
    px = _prices(settings)[["UST 10Y", "UST 30Y", "Brent", "EUR", "JPY"]]
    rows = {}
    for name, p in px.items():
        r = ret.log_returns(p.dropna()).dropna()
        base, sd = rw.hurst_shuffled_baseline(r, n_shuffles=20)
        lo = rw.lo_modified_rs(r)
        rows[name] = {
            "R/S Hurst": rw.hurst_rs(r),
            "shuffled baseline": base,
            "baseline sd": sd,
            "Lo V": lo["V"],
            "Lo rejects no long memory": "yes" if lo["reject_no_long_memory"] else "no",
        }
    df = pd.DataFrame(rows).T
    df.index.name = "daily log returns"
    return df


def correlation_figure(settings: Settings, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    px = _prices(settings)
    tickers = ["UST 2Y", "UST 10Y", "UST 30Y", "Brent", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD"]
    w = ret.log_returns(ret.resample_prices(px[tickers])).dropna()
    full = w.corr()
    last = w.loc[w.index.max() - pd.DateOffset(years=1) :].corr()

    def draw(t: Theme):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
        cmap = diverging_cmap(t)
        for ax, c, label in [
            (axes[0], full, f"{w.index.min():%Y} to {w.index.max():%Y}"),
            (axes[1], last, "Last 12 months"),
        ]:
            im = ax.imshow(c.values, vmin=-1, vmax=1, cmap=cmap)
            ax.grid(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            ax.set_xticks(range(len(tickers)), tickers, rotation=45, ha="right")
            ax.set_yticks(range(len(tickers)), tickers)
            ax.tick_params(length=0)
            for i in range(len(tickers)):
                for j in range(len(tickers)):
                    v = c.values[i, j]
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color=t.surface if abs(v) > 0.55 else t.ink,
                    )
            ax.set_title(label, loc="left", fontsize=10.5, color=t.ink2, pad=8)
        cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=t.muted, length=0)
        cb.set_label("correlation of weekly returns", color=t.ink2)
        fig.suptitle(
            "Cross-asset correlation is not stable",
            x=0.06,
            ha="left",
            fontsize=12.5,
            fontweight="bold",
            color=t.ink,
        )
        return fig

    save_light_dark(draw, _fig_path(out, "correlation_matrix.png"))
    return full, last


def _lag_lines(nonsync: pd.DataFrame) -> list[str]:
    col = f"corr({LEAD}_t, X_t+1)"
    lines = []
    for name, r in nonsync.iterrows():
        c1, cutoff = r[col], 3 / np.sqrt(r["days"])  # about three standard errors
        if c1 > cutoff:
            effect = "significant positive next-day spillover"
        elif c1 < -cutoff:
            effect = "significant negative next-day correlation"
        else:
            effect = "no detectable next-day effect"
        lines.append(f"- **{name}:** daily {r['daily corr']:.2f}, next-day {c1:.2f} ({effect}); "
                     f"lag-corrected {r['lag-corrected daily']:.2f} vs weekly "
                     f"{r['weekly corr']:.2f}.")  # fmt: skip
    return lines


def _closer(nonsync: pd.DataFrame) -> str:
    """Whether adding lagged covariances moves daily correlation towards weekly, for the
    pairs with a significant next-day effect (computed, not assumed)."""
    col = f"corr({LEAD}_t, X_t+1)"
    sig = nonsync[nonsync[col].abs() > 3 / np.sqrt(nonsync["days"])]
    if sig.empty:
        return "No pair shows a significant next-day effect."
    gap_daily = (sig["daily corr"] - sig["weekly corr"]).abs()
    gap_lag = (sig["lag-corrected daily"] - sig["weekly corr"]).abs()
    closer = [str(i) for i in sig.index if gap_lag[i] < gap_daily[i]]
    return (f"For {len(closer)} of the {len(sig)} pairs with a significant next-day effect "
            f"({', '.join(closer) or 'none'}), adding the lagged covariances brings the daily "
            "correlation closer to the weekly one.")  # fmt: skip


def _bond_caveat(sig_assets: list[str]) -> str:
    bonds = [a for a in sig_assets if a.startswith("UST")]
    if not bonds:
        return ""
    return (f" For the bond indices ({', '.join(bonds)}) part of this is mechanical: each "
            "week's return includes the carry, which follows the slowly moving yield, so the "
            "average return drifts over the decades and longer horizons look more persistent. "
            "It is not evidence of a tradable trend.")  # fmt: skip


def run(settings: Settings) -> str:
    out = settings.root / "reports" / "pillar2"
    dist = distributions(settings)
    vols = vol_estimators(out)
    nonsync, pick = nonsynchronous(settings, out)
    vr, n_tests = variance_ratios(settings)
    hu = hurst(settings)
    corr_full, corr_last = correlation_figure(settings, out)
    obs = access.series(settings, ["DGS10"]).index.max()
    fig = "reports/pillar2/figures"

    # ----------------------------------------------------- data-driven commentary
    ratio = dist["4-sd days per 100k"] / dist["normal: per 100k"]
    neg_skew = [str(i) for i in dist.index if dist.loc[i, "skew"] < -0.1]
    pos_skew = [str(i) for i in dist.index if dist.loc[i, "skew"] > 0.1]
    range_based = ["parkinson", "garman_klass", "rogers_satchell"]
    rb_bias = vols.loc[range_based, "bias vs true"]
    expected_rb = np.sqrt(1 - OVERNIGHT_SHARE) - 1
    best = str(vols["RMSE of log ratio"].idxmin())
    cc, yz = vols.loc["close_to_close"], vols.loc["yang_zhang"]
    sig_cells = [(i, c) for i in vr.index for c in vr.columns if "(sig.)" in vr.loc[i, c]]
    sig_assets = sorted({str(i) for i, _ in sig_cells})
    lo_rejects = [str(i) for i in hu.index if hu.loc[i, "Lo rejects no long memory"] == "yes"]
    oil_cad = (cell(corr_full, "Brent", "CAD"), cell(corr_last, "Brent", "CAD"))
    bond_aud = (cell(corr_full, "UST 10Y", "AUD"), cell(corr_last, "UST 10Y", "AUD"))
    ctrl = nonsync.loc[CONTROL]
    block = f"""
Data through {obs:%Y-%m-%d}. Regenerate with `uv run qrf study pillar2`; the numbers change as new
data arrive, and reproduce with your own free FRED key. Assets: the Treasury par-bond
total-return indices, Brent spot and six H.10 exchange rates (all public, ADR-0017).

### Fat tails everywhere

{
        md_table(
            dist,
            {
                "years": "{:.1f}",
                "ann. vol": "{:.1%}",
                "skew": "{:.2f}",
                "excess kurtosis": "{:.1f}",
                "4-sd days per 100k": "{:.0f}",
                "normal: per 100k": "{:.1f}",
            },
        )
    }

Every series has {ratio.min():.0f} to {ratio.max():.0f} times as many 4-standard-deviation days as a
normal distribution would produce. Negatively skewed: {", ".join(neg_skew) or "none"}; positively
skewed: {", ".join(pos_skew) or "none"}.

### Volatility estimators on bars with a known volatility

{md_table(vols, VOL_FMT)}

{picture_md(f"{fig}/vol_estimators_synthetic.png", "vol estimators")}

Public data give one price a day, so the range-based estimators are compared on simulated bars
whose true volatility is {TRUE_VOL:.0%}, with {OVERNIGHT_SHARE:.0%} of the variance arriving
overnight. Parkinson, Garman-Klass and Rogers-Satchell see only the trading session, so they
read {rb_bias.min():+.1%} to {rb_bias.max():+.1%} low (missing the overnight share alone would give
{expected_rb:+.1%}; sampling the range every five minutes also understates it). Yang-Zhang adds the
gap back ({yz["bias vs true"]:+.1%}) and has an error of {yz["RMSE of log ratio"]:.3f} against
{cc["RMSE of log ratio"]:.3f} for close-to-close. Smallest error: **{best}**.

### Non-synchronous data: noon FX fixings vs a 3:30 pm Treasury close

{md_table(nonsync, {"days": "{:.0f}"})}

{picture_md(f"{fig}/bond_fx_lead_lag.png", "lead-lag")}

FRED's H.10 exchange rates are fixed at noon New York; Treasury constant-maturity yields come
from prices at about 3:30 pm, and Brent's spot assessment from the London close. A bond move
after noon can only reach the next day's FX fixing. The {CONTROL} index, read at the same time
as the {LEAD}, is the control (next-day {ctrl[f"corr({LEAD}_t, X_t+1)"]:.2f}).

{chr(10).join(_lag_lines(nonsync))}

{_closer(nonsync)} Significance: |corr| above 3/sqrt(days), about three standard errors.

### Random-walk tests: variance ratios (Lo & MacKinlay 1988)

{md_table(vr, "{}")}

VR(q) above 1 indicates trending, below 1 mean reversion. "(sig.)" marks ratios significant at 5%
using the heteroskedasticity-robust z* **after Holm correction across all {n_tests} tests**.
Significant after correction: {", ".join(sig_assets) or "none"} ({len(sig_cells)} of {n_tests}
tests).{_bond_caveat(sig_assets)}

### Long memory? Hurst exponent vs Lo's modified R/S

{md_table(hu)}

The classical R/S Hurst exponent is above 0.5 even on shuffled data (small-sample bias), so it is
read against that baseline. Lo's modified R/S statistic, robust to short-range dependence, rejects
"no long memory" (outside [0.809, 1.862]) for: {", ".join(lo_rejects) or "none"}
({len(lo_rejects)} of {len(hu)} tests at 5%, uncorrected). With {len(hu)} tests, the chance of at
least one false rejection is {1 - 0.95 ** len(hu):.0%}.

### Cross-asset correlation

{picture_md(f"{fig}/correlation_matrix.png", "correlation")}

Weekly correlations, full sample against the last 12 months: Brent and CAD {oil_cad[0]:.2f} and
{oil_cad[1]:.2f}; the 10-year bond and AUD {bond_aud[0]:.2f} and {
        bond_aud[1]:.2f}. Correlations move
over time, which is why later pillars estimate them on rolling windows and stress them.
"""
    inject_file(settings.root / "README.md", "PILLAR2", block)
    return block
