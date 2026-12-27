"""Pillar 13: regime models.

    uv run qrf study pillar13

Step 13.3 is pure simulation (``pillar13_sim``): how late real-time regime probabilities
are, how often "regimes" are found in markets that have none, and whether exposure rules
built on a filtered regime beat simpler volatility rules. The real-data study (13.5) is added
only after its pre-registration is merged and tagged.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402
from quant_research.studies import pillar13_sim as sim  # noqa: E402

FIG_LAG = "reports/pillar13/figures/detection_lag.png"
FIG_RULES = "reports/pillar13/figures/sharpe_differences.png"
# the Hamilton filter step, shown above the first chart
FILTER_MD = (
    r"$$\xi_{t|t}(j) \propto \xi_{t|t-1}(j)\, \phi\!\left(\frac{r_t - \mu_j}{\sigma_j}\right)"
    r"\!\Big/\sigma_j, \qquad \xi_{t+1|t} = \xi_{t|t}^\top P$$"
)
TABLES = ("paths", "delays", "events", "rules")
UP, DOWN = "calm to turbulent", "turbulent to calm"
PAIRS = (
    ("regime targeting", "GARCH-t targeting"),
    ("regime targeting", "EWMA targeting"),
    ("binary regime", "binary threshold"),
)


# ---- tables ----------------------------------------------------------------------------------


def found_table(paths: pd.DataFrame) -> pd.DataFrame:
    """Per market: share of paths where BIC prefers two states, and what the two-state fit
    looks like on those paths."""
    rows = {}
    for sc in sim.SCENARIOS:
        d = paths[paths["scenario"] == sc]
        two = d[d["bic_two"] == 1.0]
        rows[sc] = {
            "BIC picks two states": float(d["bic_two"].mean()),
            "turbulent / calm sigma (median)": float(two["sigma_ratio"].median())
            if len(two) else float("nan"),
            "expected turbulent spell, days (median)": float(two["turbulent_days"].median())
            if len(two) else float("nan"),
        }  # fmt: skip
    out = pd.DataFrame(rows).T
    out.index.name = "market"
    return out


def detection_table(paths: pd.DataFrame, delays: pd.DataFrame, market: str) -> pd.DataFrame:
    """Per method: accuracy, median detection delay each way and the share of switches missed."""
    d = delays[delays["scenario"] == market]
    p = paths[paths["scenario"] == market]
    rows = {}
    for m in sim.METHODS:
        dm = d[d["method"] == m]
        up, down = dm[dm["direction"] == UP]["delay"], dm[dm["direction"] == DOWN]["delay"]
        rows[m] = {
            "accuracy": float(p[f"acc: {m}"].mean()),
            "median delay, calm to turbulent (days)": float(up.median()),
            "median delay, turbulent to calm (days)": float(down.median()),
            "switches missed": float(dm["delay"].isna().mean()),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "probability"
    return out


def rules_table(rules: pd.DataFrame, col: str) -> pd.DataFrame:
    """Mean of one metric across paths, rules by market."""
    out = rules.groupby(["rule", "scenario"])[col].mean().unstack("scenario")
    out = out.reindex(index=list(sim.RULES), columns=list(sim.TRADED))
    out.index.name = "rule"
    return out


def pair_differences(rules: pd.DataFrame) -> pd.DataFrame:
    """Sharpe of a regime rule minus its baseline on the same path: mean, a 95% interval
    from the spread across paths, and the share of paths where the regime rule is ahead."""
    wide = rules.pivot_table(index=["scenario", "seed"], columns="rule", values="sharpe")
    rows = []
    for sc in sim.TRADED:
        w = wide.loc[sc]
        for a, b in PAIRS:
            diff = (w[a] - w[b]).to_numpy()
            se = float(diff.std(ddof=1) / np.sqrt(diff.size)) if diff.size > 1 else float("nan")
            rows.append({"market": sc, "comparison": f"{a} minus {b}",
                         "mean": float(diff.mean()), "low": float(diff.mean() - 1.96 * se),
                         "high": float(diff.mean() + 1.96 * se),
                         "regime rule ahead": float(np.mean(diff > 0))})  # fmt: skip
    return pd.DataFrame(rows)


def aggregate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Raw event rows (one per switch, method and lag) to their average and count, which is
    all the report needs and keeps the saved file small."""
    g = events.groupby(["scenario", "method", "lag"])["p"]
    return pd.DataFrame({"p": g.mean(), "n": g.size()}).reset_index()


def event_curves(events: pd.DataFrame, market: str) -> pd.DataFrame:
    """Average probability of the turbulent state around calm-to-turbulent switches."""
    d = events[events["scenario"] == market]
    return d.pivot(index="lag", columns="method", values="p")[list(sim.METHODS)]


# ---- charts ----------------------------------------------------------------------------------


def _lag_figure(curves: pd.DataFrame, n_events: int, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, m in enumerate(sim.METHODS):
        ax.plot(curves.index, curves[m], color=t.series[i], lw=1.9, label=m)
    ref_line(ax, x=0, t=t, label="true switch")
    ref_line(ax, y=0.5, t=t)
    ax.set(xlabel="days from a true calm-to-turbulent switch",
           ylabel="average probability of the turbulent state", ylim=(0, 1.02))  # fmt: skip
    ax.legend(loc="lower right", labelcolor=t.ink2, fontsize=8.5)
    sub = (f"Regimes market, out-of-sample days, {n_events:,} switches across all paths; "
           "the two filtered lines almost coincide")  # fmt: skip
    chart_title(ax, "Real-time probabilities lag the smoothed ones", sub, t)
    fig.tight_layout()
    return fig


def _rules_figure(pairs: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    comps = [f"{a} minus {b}" for a, b in PAIRS]
    width = 0.22
    for i, comp in enumerate(comps):
        d = pairs[pairs["comparison"] == comp].set_index("market").loc[list(sim.TRADED)]
        xs = np.arange(len(sim.TRADED)) + (i - 1) * width
        err = np.vstack([d["mean"] - d["low"], d["high"] - d["mean"]])
        ax.errorbar(xs, d["mean"], yerr=err, fmt="o", ms=6, color=t.series[i], lw=1.5,
                    capsize=3, label=comp)  # fmt: skip
    ref_line(ax, y=0.0, t=t)
    ax.set_xticks(np.arange(len(sim.TRADED)), list(sim.TRADED))
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="difference in net Sharpe ratio\n(mean across paths, 95% interval)")
    # below the axis: the intervals reach the top corners in some markets
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, labelcolor=t.ink2,
              fontsize=8.5)  # fmt: skip
    sub = "Above zero: the rule built on the filtered regime earned the higher Sharpe ratio"
    chart_title(ax, "Regime rules against simpler volatility rules", sub, t)
    fig.tight_layout()
    return fig


# ---- text ------------------------------------------------------------------------------------


def _row(pairs: pd.DataFrame, market: str, k: int) -> pd.Series:
    a, b = PAIRS[k]
    d = pairs[(pairs["market"] == market) & (pairs["comparison"] == f"{a} minus {b}")]
    return d.iloc[0]


def _verdict(r: pd.Series) -> str:
    if r["low"] > 0:
        return "95% interval above zero"
    if r["high"] < 0:
        return "95% interval below zero"
    return "interval includes zero"


def _cell(df: pd.DataFrame, row: str, col: str) -> float:
    return float(df.loc[row, col])  # type: ignore[arg-type]


def _days(v: float) -> str:
    return f"{v:.0f} day" if round(v) == 1 else f"{v:.0f} days"


def _notes(found: pd.DataFrame, det: pd.DataFrame, pairs: pd.DataFrame) -> str:
    fp, rt, sm = (det.loc[m] for m in sim.METHODS)
    up, down = det.columns[1], det.columns[2]
    g = found.loc["GARCH"]
    two_states = _cell(found, "constant", "BIC picks two states")
    m_rt, m_sm = sim.METHODS[1], sim.METHODS[2]
    lines = [
        f"- **Lag.** In the regimes market the real-time filtered probability needs a median "
        f"{_days(_cell(det, m_rt, up))} to cross 0.5 after a calm-to-turbulent switch and "
        f"{_days(_cell(det, m_rt, down))} after a turbulent-to-calm one; the smoothed "
        f"probability needs {_days(_cell(det, m_sm, up))} and {_days(_cell(det, m_sm, down))}, "
        f"because it sees the days after. Accuracy is "
        f"{rt['accuracy']:.1%} in real time against {sm['accuracy']:.1%} smoothed. Real-time "
        f"fits are almost as good as the true parameters ({fp['accuracy']:.1%}).",
        f"- **Regimes where there are none.** BIC prefers two states in "
        f"{g['BIC picks two states']:.0%} of the pure GARCH paths, with a turbulent state "
        f"{g['turbulent / calm sigma (median)']:.1f} times as volatile as the calm one. "
        f"Volatility clustering looks like switching. With constant volatility BIC picks two "
        f"states in {two_states:.0%} of paths.",
    ]
    for market in sim.TRADED:
        r0, r1, r2 = (_row(pairs, market, k) for k in range(3))
        name = market[0].upper() + market[1:]
        lines.append(
            f"- **{name} market.** Regime targeting minus GARCH-t targeting: "
            f"{r0['mean']:+.2f} Sharpe ({_verdict(r0)}; the regime rule is ahead on "
            f"{r0['regime rule ahead']:.0%} of paths). Minus EWMA targeting: {r1['mean']:+.2f} "
            f"({_verdict(r1)}). Binary regime minus binary threshold: {r2['mean']:+.2f} "
            f"({_verdict(r2)}; ahead on {r2['regime rule ahead']:.0%} of paths)."
        )
    return "\n".join(lines)


def _na(df: pd.DataFrame) -> pd.DataFrame:
    """Cells with no value (for example no path picked two states) shown as n/a."""
    return df.astype(object).where(df.notna(), "n/a")


def block(tables: dict[str, pd.DataFrame], cfg: sim.SimConfig) -> str:
    """The README section, every number computed from the saved tables."""
    paths, rules = tables["paths"], tables["rules"]
    found = found_table(paths)
    det = detection_table(paths, tables["delays"], "regimes")
    det_vol = detection_table(paths, tables["delays"], "vol regimes")
    pairs = pair_differences(rules)
    pairs_tab = pairs.set_index(["market", "comparison"])
    pairs_tab.index = [f"{m}: {c}" for m, c in pairs_tab.index]
    pairs_tab.index.name = "comparison"
    pct, two = "{:.0%}", "{:.2f}"
    failed = int(paths["failed_refits"].fillna(0).sum())
    det_fmt = {"accuracy": "{:.1%}", "switches missed": pct}
    det_fmt.update({c: "{:.0f}" for c in det.columns[1:3]})
    det_md, det_vol_md = md_table(det, det_fmt), md_table(det_vol, det_fmt)
    found_fmt = dict(zip(found.columns, (pct, "{:.1f}", "{:.0f}"), strict=True))
    found_md = md_table(_na(found), found_fmt)
    sign = "{:+.2f}"
    pairs_md = md_table(pairs_tab, {"mean": sign, "low": sign, "high": sign,
                                    "regime rule ahead": pct})  # fmt: skip
    return f"""
### Step 13.3: what regime models can and cannot do (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar13`. Every number
below is computed by that command. {cfg.reps} paths of {cfg.n_days:,} days for each market;
the two-state model is refitted on an expanding window every {cfg.refit_every} days from day
{cfg.min_train:,}, and only filtered probabilities from those fits drive the rules
(ADR-0081). Failed refits across all paths: {failed}.

{FILTER_MD}

{picture_md(FIG_LAG, "average probability of the turbulent state around true switches")}

**How fast each probability sees a switch** (regimes market, out-of-sample days; a switch
counts when the new spell lasts 10 days or more):

{det_md}

Same, when only volatility switches (vol regimes market):

{det_vol_md}

**Regimes found by BIC** (full-sample fits, one and two states):

{found_md}

{picture_md(FIG_RULES, "Sharpe difference of regime rules against volatility rules by market")}

**Net Sharpe ratio by rule** (mean across paths, 1 bp one-way cost, weight set at the close
and earned the next day):

{md_table(rules_table(rules, "sharpe"), two)}

**Regime rule minus its baseline, on the same paths:**

{pairs_md}

**Volatility of volatility** (scale-free; lower is steadier risk):

{md_table(rules_table(rules, "vol_of_vol"), two)}

{_notes(found, det, pairs)}
"""


# ---- entry points ----------------------------------------------------------------------------


def _figures(tables: dict[str, pd.DataFrame], root: Path) -> None:
    curves = event_curves(tables["events"], "regimes")
    ev = tables["events"]
    n_events = int(ev[(ev["scenario"] == "regimes") & (ev["lag"] == 0)
                      & (ev["method"] == sim.METHODS[0])]["n"].iloc[0])  # fmt: skip
    pairs = pair_differences(tables["rules"])
    save_light_dark(lambda t: _lag_figure(curves, n_events, t), root / FIG_LAG)
    save_light_dark(lambda t: _rules_figure(pairs, t), root / FIG_RULES)


def run(settings: Settings, cfg: sim.SimConfig | None = None) -> str:
    cfg = cfg or sim.SimConfig()
    out = settings.root / "reports" / "pillar13"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tables = sim.run_study(cfg)
    tables["events"] = aggregate_events(tables["events"])
    for key, df in tables.items():
        df.to_csv(out / f"sim_{key}.csv", index=False)
    return compose(settings, cfg)


def compose(settings: Settings, cfg: sim.SimConfig | None = None) -> str:
    """Charts and the README section from the saved tables."""
    cfg = cfg or sim.SimConfig()
    out = settings.root / "reports" / "pillar13"
    tables = {k: pd.read_csv(out / f"sim_{k}.csv") for k in TABLES}
    _figures(tables, settings.root)
    text = block(tables, cfg)
    real = out / "real"
    if (real / "manifest.json").exists():
        from quant_research.studies import pillar13_real_report

        text = pillar13_real_report.block(real) + "\n" + text
    inject_file(settings.root / "README.md", "PILLAR13-SECTION", text)
    return text


STUDY_NAME = "pillar13"  # `qrf study pillar13` (studies/registry.py)
