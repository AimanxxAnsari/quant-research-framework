"""Pillar 6, step 6.3: how the pair tests behave when the answer is known.

    uv run qrf study pillar6

Pure simulation with fixed seeds, so the numbers reproduce exactly. Three questions:

1. False positives on unrelated random walks: Engle-Granger with one ordering, Engle-Granger
   keeping the better of two orderings, and Johansen with the constant restricted (ours) or
   unrestricted (statsmodels' default).
2. Power on true pairs, by half-life and sample length.
3. Selection: ten true pairs hidden among thirty unrelated walks. Which method picks them out:
   the distance method, the ten smallest Engle-Granger p-values, or Engle-Granger with a
   multiple-testing correction?
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import NullLocator, PercentFormatter  # noqa: E402

from quant_research.data.settings import Settings  # noqa: E402
from quant_research.pairs.screen import eg_screen, engle_granger, engle_granger_both, johansen, ssd  # noqa: E402
from quant_research.pairs.simulate import PairSpec, simulate_pair  # noqa: E402
from quant_research.plotting import Theme, legend_top, picture_md, ref_line, save_light_dark  # noqa: E402
from quant_research.plotting import title as chart_title  # noqa: E402
from quant_research.reporting import inject_file, md_table  # noqa: E402
from quant_research.studies import pillar6_copula, pillar6_hedge, pillar6_pca  # noqa: E402
from quant_research.validation.multiple_testing import bhy, holm  # noqa: E402

ALPHA = 0.05
LENGTHS = (250, 1000)
HALF_LIVES = (5, 10, 20, 40, 80)
N_TRUE, N_NOISE, SELECT_DAYS = 10, 30, (500, 2000)
N_PAIRS = (2 * N_TRUE + N_NOISE) * (2 * N_TRUE + N_NOISE - 1) // 2


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _walks(n: int, k: int, seed: int) -> np.ndarray:
    return np.cumsum(_rng(seed).normal(0.0, 0.01, (n, k)), axis=0)


def size_study(reps: int = 2000) -> pd.DataFrame:
    """Share of unrelated pairs called cointegrated at 5%, by test and sample length."""
    rows: dict[str, dict[str, float]] = {}
    for n in LENGTHS:
        hits = {"eg": 0, "eg_both": 0, "jo_r": 0, "jo_u": 0}
        for s in range(reps):
            w = _walks(n, 2, 60_000 + n + s * 7)
            hits["eg"] += engle_granger(w[:, 0], w[:, 1]).p_value < ALPHA
            hits["eg_both"] += engle_granger_both(w[:, 0], w[:, 1]) < ALPHA
            hits["jo_r"] += johansen(w).rank > 0
            hits["jo_u"] += johansen(w, constant="unrestricted").rank > 0
        rows[f"{n} days"] = {k: v / reps for k, v in hits.items()}
    labels = {
        "eg": "Engle-Granger, one ordering",
        "eg_both": "Engle-Granger, better of two orderings",
        "jo_r": "Johansen, constant restricted (ours)",
        "jo_u": "Johansen, constant unrestricted (statsmodels default)",
    }
    out = pd.DataFrame(rows).rename(index=labels)
    out.index.name = "test (nominal 5%)"
    return out


def power_study(reps: int = 400) -> pd.DataFrame:
    """Share of true pairs (beta 1.5) found at 5%, by half-life, length and test."""
    rows = []
    for n in LENGTHS:
        for hl in HALF_LIVES:
            eg = jo = 0
            for s in range(reps):
                p = simulate_pair(PairSpec(n=n, beta=1.5, half_life=hl), _rng(70_000 + s))
                eg += engle_granger(p.y, p.x).p_value < ALPHA
                jo += johansen(np.column_stack([p.y, p.x])).rank > 0
            rows.append({"days": n, "half_life": hl, "Engle-Granger": eg / reps,
                         "Johansen": jo / reps})  # fmt: skip
    return pd.DataFrame(rows)


def _universe(seed: int, days: int) -> tuple[pd.DataFrame, set[frozenset[str]]]:
    r = _rng(seed)
    cols, truth = {}, set()
    for i in range(N_TRUE):
        beta, hl, sx = r.uniform(0.5, 2.0), r.uniform(5, 40), r.uniform(0.005, 0.015)
        spec = PairSpec(n=days, beta=float(beta), half_life=float(hl), x_sigma=float(sx))
        p = simulate_pair(spec, r)
        cols[f"y{i}"], cols[f"x{i}"] = p.y, p.x
        truth.add(frozenset((f"y{i}", f"x{i}")))
    for j in range(N_NOISE):
        cols[f"w{j}"] = np.cumsum(r.normal(0.0, r.uniform(0.003, 0.015), days))
    return pd.DataFrame(cols), truth


SELECTORS = {
    "ssd": "Distance: 10 smallest SSD",
    "eg10": "Engle-Granger: 10 smallest p-values",
    "raw": "Engle-Granger: p < 5%, no correction",
    "holm": "Engle-Granger: Holm at 5%",
    "bhy": "Engle-Granger: BHY at 5%",
}


def _picks(df: pd.DataFrame) -> dict[str, list[frozenset[str]]]:
    eg = eg_screen(df)
    pairs = [frozenset((a, b)) for a, b in zip(eg["a"], eg["b"], strict=True)]
    p = eg["p_value"].to_numpy()

    def passing(adj: np.ndarray) -> list[frozenset[str]]:
        return [q for q, pv in zip(pairs, adj, strict=True) if pv < ALPHA]

    return {"ssd": [frozenset(ix) for ix in ssd(df).index[:N_TRUE]], "eg10": pairs[:N_TRUE],
            "raw": passing(p), "holm": passing(holm(p)), "bhy": passing(bhy(p))}  # fmt: skip


def selection_study(reps: int = 30) -> pd.DataFrame:
    """Average true and false pairs picked by each method, per sample length."""
    rows = []
    for days in SELECT_DAYS:
        counts: dict[str, list[tuple[int, int]]] = {k: [] for k in SELECTORS}
        for s in range(reps):
            df, truth = _universe(80_000 + s, days)
            for k, chosen in _picks(df).items():
                true = sum(q in truth for q in chosen)
                counts[k].append((true, len(chosen) - true))
        for k, v in counts.items():
            t, f = np.mean([c[0] for c in v]), np.mean([c[1] for c in v])
            rows.append({"key": k, "days": days, "true": t, "false": f})
    return pd.DataFrame(rows)


Counts = dict[tuple[str, int], tuple[float, float]]


def _counts(sel: pd.DataFrame) -> Counts:
    """(method, days) -> (average true pairs, average false pairs)."""
    rows = sel[["key", "days", "true", "false"]].itertuples(index=False)
    return {(str(k), int(d)): (float(t), float(f)) for k, d, t, f in rows}


def _selection_table(sel: pd.DataFrame) -> pd.DataFrame:
    c = _counts(sel)
    cols: dict[str, list[float]] = {}
    for days in SELECT_DAYS:
        cols[f"true pairs, {days:,} days"] = [c[(k, days)][0] for k in SELECTORS]
        cols[f"false pairs, {days:,} days"] = [c[(k, days)][1] for k in SELECTORS]
    out = pd.DataFrame(
        cols, index=pd.Index(list(SELECTORS.values()), name="method (10 true pairs exist)")
    )
    return out


def _power_figure(pw: pd.DataFrame, t: Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4))
    for ci, test in enumerate(("Engle-Granger", "Johansen")):
        for n, style in zip(LENGTHS, ("--", "-"), strict=True):
            d = pw[pw["days"] == n]
            ax.plot(d["half_life"], d[test], style, marker="o", ms=4, color=t.series[ci],
                    lw=1.6, label=f"{test}, {n:,} days")  # fmt: skip
    ref_line(ax, y=ALPHA, t=t)
    # label on the left, where every curve is far above the 5% line
    ax.annotate("5% (false-positive rate)", (0.01, ALPHA), xycoords=("axes fraction", "data"),
                xytext=(0, 3), textcoords="offset points", ha="left", va="bottom",
                fontsize=8.5, color=t.ink2)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xticks(list(HALF_LIVES), [str(h) for h in HALF_LIVES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(xlabel="true half-life of the spread (days)", ylabel="pairs found at 5%",
           ylim=(0, 1.05))  # fmt: skip
    sub = "Share of true pairs (hedge ratio 1.5) found; 400 simulations per point"
    chart_title(ax, "Slow mean reversion is hard to detect in short samples", sub, t)
    legend_top(ax, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def _power_table(pw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=[f"{h} days" for h in HALF_LIVES])
    for test in ("Engle-Granger", "Johansen"):
        for n in LENGTHS:
            out[f"{test}, {n:,} days"] = pw[pw["days"] == n][test].to_numpy()
    out.index.name = "half-life"
    return out


def _selection_notes(sel: pd.DataFrame) -> str:
    c = _counts(sel)
    short, long_ = SELECT_DAYS
    lines = []
    for days in SELECT_DAYS:
        d, e = c[("ssd", days)][0], c[("eg10", days)][0]
        better = "the distance method" if d > e else "Engle-Granger"
        lines.append(
            f"- {days:,} days: the 10 closest pairs by distance hold {d:.1f} true pairs, the 10 "
            f"smallest Engle-Granger p-values {e:.1f}; {better} does better."
        )
    raw_t, raw_f = c[("raw", short)]
    hs_t, hs_f = c[("holm", short)]
    hl_t = c[("holm", long_)][0]
    lines.append(
        f"- Without a correction, Engle-Granger at {short:,} days passes {raw_t:.1f} true and "
        f"{raw_f:.1f} false pairs. Holm cuts the false ones to {hs_f:.1f} but keeps only "
        f"{hs_t:.1f} true pairs at {short:,} days, against {hl_t:.1f} at {long_:,} days: with "
        f"{N_PAIRS:,} candidates the bar is p < {ALPHA / N_PAIRS:.0e}."
    )
    return "\n".join(lines)


def _block(size: pd.DataFrame, pw: pd.DataFrame, sel: pd.DataFrame) -> str:
    pct = "{:.1%}"
    big = f"{LENGTHS[-1]} days"
    one, both, jo_r, jo_u = (float(size.iloc[i][big]) for i in range(4))
    return f"""
Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar6`. Every number
below is computed by that command.

**False positives on unrelated random walks** (2,000 pairs per cell):

{md_table(size, pct)}

- Keeping the better of the two Engle-Granger orderings is a second test in disguise:
  {both:.1%} against {one:.1%} for one ordering at {LENGTHS[-1]:,} days.
- statsmodels' Johansen default leaves the constant unrestricted, which assumes trending
  prices. On driftless walks it calls {jo_u:.1%} of unrelated pairs cointegrated; restricting
  the constant to the cointegrating relation gives {jo_r:.1%} (still a little above 5% in
  finite samples).

**Power on true pairs:**

{picture_md("reports/pillar6/figures/pair_test_power.png", "power by half-life")}

{md_table(_power_table(pw), pct)}

**Selection:** {N_TRUE} true pairs (hedge ratios 0.5 to 2, half-lives 5 to 40 days) hidden among
{N_NOISE} unrelated walks: {2 * N_TRUE + N_NOISE} series, {N_PAIRS:,} candidate pairs, 30
repetitions per length. Average pairs picked:

{md_table(_selection_table(sel), "{:.1f}")}

{_selection_notes(sel)}
"""


def run(settings: Settings) -> str:
    out: Path = settings.root / "reports" / "pillar6"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    size, pw, sel = size_study(), power_study(), selection_study()
    size.to_csv(out / "false_positives.csv")
    pw.to_csv(out / "power.csv", index=False)
    sel.to_csv(out / "selection.csv", index=False)
    save_light_dark(lambda t: _power_figure(pw, t), out / "figures" / "pair_test_power.png")
    block = _block(size, pw, sel) + pillar6_hedge.block(out) + pillar6_pca.block(out)
    block += pillar6_copula.block(out)
    inject_file(settings.root / "README.md", "PILLAR6", block)
    return block


STUDY_NAME = "pillar6"  # `qrf study pillar6` (studies/registry.py)
