"""Pillar 11: volatility forecasting.

    uv run qrf study pillar11

Step 11.2 is pure simulation (``pillar11_proxy``): what each loss rewards when the target is
a noisy proxy, and whether the losses and tests pick the right model. The real-data
comparison (step 11.4) is added after its pre-registration is merged.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.plotting import Theme, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402
from quant_research.studies import pillar11_proxy as px  # noqa: E402

FIG = "reports/pillar11/figures/loss_optimal_scale.png"


def _scale_figure(scale: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for ci, name in enumerate(px.LOSS_NAMES):
        d = scale[scale["loss"] == name]
        c = t.series[ci]
        ax.plot(d["horizon"], d["closed_form"], "--", color=c, lw=1.3)
        ax.plot(d["horizon"], d["garch_t"], "-", marker="o", ms=4, color=c, lw=1.8)
    ref_line(ax, y=1.0, t=t)
    ax.set_xscale("log")
    ax.set_xticks(list(px.HORIZONS), [f"{h}" for h in px.HORIZONS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="forecast horizon = days of squared returns in the proxy",
           ylabel="multiple of the true variance\nthat minimises the loss",
           ylim=(0, 1.15))  # fmt: skip
    handles = [Line2D([], [], color=t.series[i], lw=1.8, label=n)
               for i, n in enumerate(px.LOSS_NAMES)]  # fmt: skip
    handles += [
        Line2D([], [], color=t.ink2, lw=1.8, marker="o", ms=4, label="GARCH-t simulation"),
        Line2D([], [], color=t.ink2, lw=1.3, ls="--", label="closed form (normal)"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=2, labelcolor=t.ink2, fontsize=8.5)
    sub = (
        "Robust losses (MSE, QLIKE) reward close to the truth; "
        "the others reward a forecast that is too low"
    )
    chart_title(ax, "What each loss rewards when the target is noisy", sub, t)
    fig.tight_layout()
    return fig


def _scale_table(scale: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=pd.Index(list(px.LOSS_NAMES), name="loss"))
    for h in px.HORIZONS:
        d = scale[scale["horizon"] == h].set_index("loss")
        out[f"closed form, {h}d"] = d["closed_form"]
        out[f"GARCH-t, {h}d"] = d["garch_t"]
    return out


def _cell(df: pd.DataFrame, row: str, col: str) -> float:
    return float(df.loc[row, col])  # type: ignore[arg-type]


def _notes(
    scale: pd.DataFrame,
    w1: pd.DataFrame,
    w22: pd.DataFrame,
    tests: pd.DataFrame,
    size: pd.DataFrame,
) -> str:
    def pick(loss: str, col: str) -> pd.Series:
        return scale[scale["loss"] == loss].set_index("horizon")[col]

    q, m = pick("QLIKE", "garch_t"), pick("MSE", "garch_t")
    mae_cf, mae_sim = float(pick("MAE", "closed_form")[1]), float(pick("MAE", "garch_t")[1])
    half = "Oracle x 0.5"
    gjr_win = "DM: GJR-t significantly better"
    dm1, dm22 = _cell(tests, gjr_win, "QLIKE, 1d"), _cell(tests, gjr_win, "QLIKE, 22d")
    keep_garch = _cell(tests, "MCS keeps GARCH-t", "QLIKE, 1d")
    col = "false rejections at 5%"
    size1, size22 = _cell(size, "1 day", col), _cell(size, "22 days", col)
    lines = [
        f"- QLIKE rewards {q.min():.2f} to {q.max():.2f} times the true variance on GARCH-t "
        f"returns at every horizon. MSE gives {m.min():.2f} to {m.max():.2f}: robust in "
        "expectation, but fat tails make its sample minimum noisy.",
        f"- MAE against one day of squared returns rewards {mae_cf:.2f} times the truth with "
        f"normal returns and {mae_sim:.2f} with GARCH-t returns. Fat tails push every "
        "non-robust loss further from the truth than the closed form says.",
        f"- Ranking: with a 1-day target, MAE ranks half the true variance first in "
        f"{_cell(w1, half, 'MAE (not robust)'):.0%} of markets and QLIKE in "
        f"{_cell(w1, half, 'QLIKE'):.0%}. QLIKE ranks the oracle first in "
        f"{_cell(w1, 'Oracle', 'QLIKE'):.0%} at 1 day and {_cell(w22, 'Oracle', 'QLIKE'):.0%} "
        "at 22 days.",
        f"- Power: in a market that really is GJR, a QLIKE Diebold-Mariano test finds GJR-t "
        f"significantly better than GARCH-t in {dm1:.0%} of ten-year samples at 1 day and "
        f"{dm22:.0%} at 22 days. The MCS keeps GARCH-t in {keep_garch:.0%} of them at 1 day.",
        f"- Size: when two forecasts are equally good, DM rejects at 5% in {size1:.1%} of "
        f"samples with 1-day losses and {size22:.1%} with overlapping 22-day losses. 22-day DM "
        "p-values are too small and are read with that in mind.",
    ]
    return "\n".join(lines)


def block(scale: pd.DataFrame, rank: pd.DataFrame, size: pd.DataFrame) -> str:
    w1, w22 = px.win_shares(rank, 1), px.win_shares(rank, 22)
    tests = px.tests_table(rank)
    n_markets = rank["seed"].nunique()
    pct = "{:.0%}"
    return f"""
### Step 11.2: judging forecasts against a noisy target (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar11`. Every number
below is computed by that command. The true variance is never observed, so forecasts are
scored against the sum of squared returns over the horizon. Patton (2011): only some losses
rank forecasts the same way against this noisy proxy as against the truth.

$$\\text{{QLIKE}}(f, y) = \\frac{{y}}{{f}} + \\ln f, \\qquad \\text{{MSE}}(f, y) = (y - f)^2$$

{picture_md(FIG, "loss-minimising multiple of the true variance by loss and horizon")}

**Multiple of the true variance that minimises each loss** (closed form: normal returns,
constant variance; simulated: 200,000 days of GARCH-t returns with 6 degrees of freedom):

{md_table(_scale_table(scale), "{:.2f}")}

**Which forecast ranks first** in {n_markets} simulated GJR-t markets (four years to fit, ten
years out of sample, refit yearly). 1-day target:

{md_table(w1, pct)}

22-day target:

{md_table(w22, pct)}

**Tests** (robust losses only; Diebold-Mariano at 5%, Model Confidence Set at 90%):

{md_table(tests, pct)}

{_notes(scale, w1, w22, tests, size)}
"""


def run(settings: Settings) -> str:
    out: Path = settings.root / "reports" / "pillar11"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    scale = px.scale_study()
    rank = px.ranking_study(reps=200)
    size = px.dm_size_study()
    scale.to_csv(out / "loss_optimal_scale.csv", index=False)
    rank.to_csv(out / "ranking_runs.csv", index=False)
    size.to_csv(out / "dm_size.csv")
    save_light_dark(lambda t: _scale_figure(scale, t), settings.root / FIG)
    return compose(settings)


def compose(settings: Settings) -> str:
    """The whole README section from saved results: real data first (if run), then simulation."""
    out = settings.root / "reports" / "pillar11"
    scale = pd.read_csv(out / "loss_optimal_scale.csv")
    rank = pd.read_csv(out / "ranking_runs.csv")
    size = pd.read_csv(out / "dm_size.csv", index_col=0)
    text = block(scale, rank, size)
    real = out / "real"
    if (real / "manifest.json").exists():
        from quant_research.studies import pillar11_report

        text = pillar11_report.block(settings, real) + "\n" + text
    inject_file(settings.root / "README.md", "PILLAR11-SECTION", text)
    return text


STUDY_NAME = "pillar11"  # `qrf study pillar11` (studies/registry.py)
