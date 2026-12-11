"""Pillar 6, step 6.5a: PCA stat arb when the answer is known.

Part of ``uv run qrf study pillar6``. Pure simulation with fixed seeds; no real curve statistic
is computed before the pre-registration.

1. Stock panel: how often the s-score is defined for stocks whose residual truly mean-reverts
   and for random-walk stocks, and how well it tracks the true residual, for two half-life
   filters, with and without the Kendall correction.
2. Simulated curve: does the PCA residual recover each tenor's true noise and half-life?
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from quant_research.pairs.ou import fit_ou  # noqa: E402
from quant_research.pairs.pca import curve_residuals, fit_curve_pca, pca_s_scores  # noqa: E402
from quant_research.pairs.simulate import (  # noqa: E402
    CurveSpec,
    PanelSpec,
    simulate_curve,
    simulate_panel,
)
from quant_research.plotting import Theme, legend_top, picture_md, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import md_table  # noqa: E402

PANEL = PanelSpec(n_days=1260, n_stocks=60, n_sectors=4, half_life_range=(3.0, 20.0),
                  share_random_walk=0.25)  # fmt: skip
FILTERS = ((15.0, False), (15.0, True), (30.0, False), (30.0, True))
K, PCA_WINDOW = 5, 252


def _label(mh: float, bc: bool) -> str:
    return f"half-life < {mh:.0f}, {'corrected' if bc else 'raw'}"


def panel_study(reps: int = 5) -> pd.DataFrame:
    """Share of days scored (mean-reverting vs random-walk stocks) and the median correlation
    of the s-score with the true residual level, per filter."""
    acc: dict[str, list[tuple[float, float, float]]] = {_label(*f): [] for f in FILTERS}
    for s in range(reps):
        p = simulate_panel(PANEL, np.random.default_rng(97_000 + s))
        mr = np.isfinite(p.half_life)
        truth = p.residual[1:]
        for mh, bc in FILTERS:
            sc = pca_s_scores(p.returns, K, PCA_WINDOW, 60, mh, bc)[PCA_WINDOW:]
            tr = truth[PCA_WINDOW:]
            scored = np.isfinite(sc).mean(axis=0)
            corr = []
            for i in np.flatnonzero(mr):
                ok = np.isfinite(sc[:, i])
                if ok.sum() > 30:
                    corr.append(np.corrcoef(sc[ok, i], tr[ok, i])[0, 1])
            acc[_label(mh, bc)].append((scored[mr].mean(), scored[~mr].mean(), np.median(corr)))
    out = pd.DataFrame(
        {
            k: {
                "days scored, mean-reverting": np.mean([a[0] for a in v]),
                "days scored, random walk": np.mean([a[1] for a in v]),
                "median corr with true residual": np.mean([a[2] for a in v]),
            }
            for k, v in acc.items()
        }  # fmt: skip
    ).T
    out.index.name = "filter"
    return out


def curve_study() -> pd.DataFrame:
    """Per tenor: true noise half-life, half-life fitted on the PCA residual, and correlation
    of the residual with the true noise."""
    spec = CurveSpec()
    c = simulate_curve(spec, np.random.default_rng(98_000))
    fit = fit_curve_pca(c.yields, k=3)
    r = curve_residuals(c.yields, fit)
    rows = {}
    for j, tenor in enumerate(spec.tenors):
        rows[f"{tenor:g}y"] = {
            "true half-life": spec.noise_half_life[j],
            "fitted half-life": fit_ou(r[:, j]).half_life,
            "corr with true noise": float(np.corrcoef(r[:, j], c.noise[:, j])[0, 1]),
        }
    out = pd.DataFrame(rows).T
    out.index.name = f"tenor (3 factors explain {fit.explained.sum():.1%})"
    return out


def _panel_figure(tab: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(tab))
    labels = {"days scored, mean-reverting": "Mean-reverting stocks",
              "days scored, random walk": "Random-walk stocks"}  # fmt: skip
    for i, (col, lab) in enumerate(labels.items()):
        ax.bar(x + (i - 0.5) * 0.38, tab[col], width=0.36, color=t.series[i], label=lab)
    ax.set_xticks(x, list(tab.index))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(ylabel="days with an s-score", ylim=(0, 1.18))
    sub = "Share of days each stock passes the half-life filter; 5 simulated 60-stock panels"
    chart_title(ax, "The half-life filter lets many random walks through", sub, t)
    legend_top(ax, ncol=2, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def block(out: Path) -> str:
    """Run both parts, save CSVs and the chart, return the README text."""
    pan, cur = panel_study(), curve_study()
    pan.to_csv(out / "pca_panel.csv")
    cur.to_csv(out / "pca_curve.csv")
    save_light_dark(lambda t: _panel_figure(pan, t), out / "figures" / "pca_filter.png")
    v = pan.to_numpy(dtype=float)
    raw15, cor15 = v[0], v[1]
    gap_raw, gap_cor = raw15[0] - raw15[1], cor15[0] - cor15[1]
    c = cur.to_numpy(dtype=float)
    worst = str(cur.index[int(np.argmin(c[:, 2]))])
    return f"""
### PCA residuals when the answer is known

**Stocks** (Avellaneda and Lee 2010): {K} principal components on {PCA_WINDOW} days, OU fit
on the last 60 days of each stock's cumulative residual. Simulated panels of
{PANEL.n_stocks} stocks, a quarter of them with random-walk residuals:

{picture_md("reports/pillar6/figures/pca_filter.png", "PCA half-life filter")}

{
        md_table(
            pan,
            {
                "days scored, mean-reverting": "{:.1%}",
                "days scored, random walk": "{:.1%}",
                "median corr with true residual": "{:.2f}",
            },
        )
    }

- With a 15-day half-life filter and raw estimates, random-walk stocks still get a score on
  {raw15[1]:.1%} of days (mean-reverting: {raw15[0]:.1%}). The Kendall correction widens
  the gap from {100 * gap_raw:.1f} to {100 * gap_cor:.1f} percentage points, but scores the
  true mean-reverters less often ({cor15[0]:.1%}).

**Curve:** simulated Nelson-Siegel curve with OU noise per tenor, three PCA factors from yield
changes; the residual is what a butterfly trades. No real-curve statistic is computed until the
pre-registration is tagged.

{md_table(cur, "{:.2f}")}

- The residual's correlation with the true tenor noise ranges from {c[:, 2].min():.2f}
  ({worst}) to {c[:, 2].max():.2f}; fitted half-lives range from {c[:, 1].min():.1f} to
  {c[:, 1].max():.1f} days against true values of {c[:, 0].min():.0f} to {c[:, 0].max():.0f}.
  Removing the factors mixes each tenor's residual with its neighbours', most at the weakest
  tenor, so a single-tenor residual is a blend of nearby mispricings.
"""
