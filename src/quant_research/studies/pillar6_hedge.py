"""Pillar 6, step 6.4: hedge ratios and half-lives when the answer is known.

Part of ``uv run qrf study pillar6``. Pure simulation with fixed seeds.

1. Hedge-ratio tracking: Kalman (noise by maximum likelihood) against rolling OLS on 60 and 250
   days, for constant and drifting true ratios, with a white-noise spread (the Kalman model is
   exactly right) and an autocorrelated one (half-life 10 days, the realistic case).
2. Half-life estimates by window length, raw and Kendall bias-corrected.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_research.pairs.hedge import fit_kalman, kalman_hedge, rolling_ols  # noqa: E402
from quant_research.pairs.ou import fit_ou  # noqa: E402
from quant_research.pairs.simulate import PairSpec, simulate_pair  # noqa: E402
from quant_research.plotting import Theme, legend_top, picture_md, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import md_table  # noqa: E402
from quant_research.validation.synthetic import ou  # noqa: E402

WHITE = 1e-3  # half-life far below a day: a white-noise spread
DAYS, SKIP = 2000, 250  # score from day 250, when every method has a full window
SETTINGS = {
    "constant ratio, white-noise spread": (0.0, WHITE),
    "constant ratio, spread half-life 10": (0.0, 10.0),
    "drifting ratio, white-noise spread": (0.002, WHITE),
    "drifting ratio, spread half-life 10": (0.002, 10.0),
}
METHODS = ("Kalman (MLE)", "rolling OLS 60", "rolling OLS 250")
HL_TRUE, HL_WINDOWS = (10.0, 30.0), (60, 120, 250, 1000)


def _estimates(spec: PairSpec, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    p = simulate_pair(spec, np.random.default_rng(seed))
    est = {
        "Kalman (MLE)": kalman_hedge(p.y, p.x, fit_kalman(p.y, p.x)).beta,
        "rolling OLS 60": rolling_ols(p.y, p.x, 60).beta,
        "rolling OLS 250": rolling_ols(p.y, p.x, 250).beta,
    }
    return p.beta, est


def tracking_study(reps: int = 30) -> pd.DataFrame:
    """Median RMSE of each method's hedge ratio against the truth, per setting."""
    rows = {}
    for name, (beta_sigma, hl) in SETTINGS.items():
        spec = PairSpec(n=DAYS, beta=1.0, beta_sigma=beta_sigma, half_life=hl)
        errs: dict[str, list[float]] = {m: [] for m in METHODS}
        for s in range(reps):
            truth, est = _estimates(spec, 90_000 + s)
            for m in METHODS:
                errs[m].append(float(np.sqrt(np.mean((est[m][SKIP:] - truth[SKIP:]) ** 2))))
        rows[name] = {m: float(np.median(v)) for m, v in errs.items()}
    out = pd.DataFrame(rows).T
    out.index.name = "setting (true ratio starts at 1)"
    return out


def half_life_study(reps: int = 500) -> pd.DataFrame:
    """Median estimated half-life by window, raw and bias-corrected."""
    rows = {}
    for w in HL_WINDOWS:
        row = {}
        for hl in HL_TRUE:
            fits = [ou(w, hl, 0.01, np.random.default_rng(95_000 + s)) for s in range(reps)]
            row[f"true {hl:.0f}: raw"] = float(np.median([fit_ou(x).half_life for x in fits]))
            row[f"true {hl:.0f}: corrected"] = float(
                np.median([fit_ou(x, bias_correct=True).half_life for x in fits])
            )
        rows[f"{w:,} days"] = row
    out = pd.DataFrame(rows).T
    out.index.name = "window"
    return out


def _tracking_figure(t: Theme) -> plt.Figure:
    spec = PairSpec(n=DAYS, beta=1.0, beta_sigma=0.002, half_life=10.0)
    truth, est = _estimates(spec, 90_000)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    days = np.arange(DAYS)
    ax.plot(days, truth, color=t.ink, lw=2.2, label="true ratio")
    for i, m in enumerate(METHODS):
        ax.plot(days, est[m], color=t.series[i], lw=1.1, label=m)
    ax.set_xlim(0, DAYS)
    lo = min(np.nanmin(v) for v in [truth, *est.values()])
    hi = max(np.nanmax(v) for v in [truth, *est.values()])
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.22 * (hi - lo))  # headroom for the legend row
    ax.set(xlabel="trading day", ylabel="hedge ratio")
    sub = "One simulated pair: ratio steps 0.002 a day, spread half-life 10 days"
    chart_title(ax, "Tracking a drifting hedge ratio", sub, t)
    legend_top(ax, ncol=4, t=t, loc="upper left")
    fig.tight_layout()
    return fig


Table = dict[str, dict[str, float]]


def _as_table(df: pd.DataFrame) -> Table:
    values = df.to_numpy(dtype=float)
    cols = [str(c) for c in df.columns]
    return {str(i): dict(zip(cols, map(float, row), strict=True))
            for i, row in zip(df.index, values, strict=True)}  # fmt: skip


def _tracking_notes(tr: Table) -> str:
    wins = sum(min(METHODS, key=lambda m: tr[name][m]) == METHODS[0] for name in SETTINGS)
    names = list(SETTINGS)
    # autocorrelated spread against white noise, same ratio path type
    k = tr[names[3]][METHODS[0]] / tr[names[2]][METHODS[0]]
    o = tr[names[3]][METHODS[2]] / tr[names[2]][METHODS[2]]
    return (
        f"- The Kalman filter has the lowest error in {wins} of {len(SETTINGS)} settings. Its "
        "model assumes a white-noise spread; with a drifting ratio, an autocorrelated spread "
        f"(half-life 10) multiplies its error by {k:.1f} and rolling OLS 250's by {o:.1f}."
    )


def _half_life_notes(hv: Table) -> str:
    w0 = f"{HL_WINDOWS[0]:,} days"
    lines = []
    for hl in HL_TRUE:
        raw = hv[w0][f"true {hl:.0f}: raw"]
        fix = hv[w0][f"true {hl:.0f}: corrected"]
        col = f"true {hl:.0f}: corrected"
        gaps = {w: abs(hv[f"{w:,} days"][col] - hl) for w in HL_WINDOWS}
        worst = max(gaps, key=lambda w: gaps[w])
        wv = hv[f"{worst:,} days"][col]
        lines.append(
            f"- True half-life {hl:.0f} days: on {HL_WINDOWS[0]}-day windows the raw median is "
            f"{raw:.1f} and the corrected one {fix:.1f}; the corrected median is furthest off on "
            f"{worst:,}-day windows ({wv:.1f})."
        )
    return "\n".join(lines)


def block(out: Path) -> str:
    """Run both parts, save the CSVs and chart, return the README text."""
    track, hl = tracking_study(), half_life_study()
    track.to_csv(out / "hedge_tracking.csv")
    hl.to_csv(out / "half_life_by_window.csv")
    save_light_dark(_tracking_figure, out / "figures" / "hedge_tracking.png")
    tr, hv = _as_table(track), _as_table(hl)
    notes = (_tracking_notes(tr), _half_life_notes(hv))
    return f"""
### Hedge ratios and half-lives when the answer is known

Median error (RMSE of the estimated hedge ratio against the truth, days {SKIP} to {DAYS:,}),
{len(SETTINGS)} settings, 30 simulated pairs each. Every estimate on day $t$ uses data up to day
$t-1$ only.

{picture_md("reports/pillar6/figures/hedge_tracking.png", "hedge tracking")}

{md_table(track, "{:.3f}")}

{notes[0]}

**Half-lives by window** (median of 500 simulated OU paths; corrected = Kendall bias
correction):

{md_table(hl, "{:.1f}")}

{notes[1]}

These are errors in the hedge ratio and the half-life, not trading results; the trading
comparison runs through the backtest engines in the pre-registered study.
"""
