"""Pillar 11, step 11.2: what each loss rewards when the target is a noisy proxy.

Pure simulation with fixed seeds, so the numbers reproduce exactly. Two questions:

1. Which forecast does each loss reward? For every loss and horizon, the multiple k of the
   true variance that minimises the average loss against the h-day sum of squared returns.
   Closed form for normal returns with constant variance (Patton 2011), and simulated on
   GARCH-t returns, which have fat tails and moving variance.
2. Does the loss pick the right model? In a simulated GJR-t market, six forecasts compete:
   the true variance (oracle), half the true variance, fitted GARCH-t and GJR-t, EWMA and a
   21-day mean. How often does each loss rank each one first, how often does a
   Diebold-Mariano test separate GJR from GARCH, and how often does the Model Confidence Set
   keep each forecast?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_research.vol import Ewma, Garch, RollingMean, RollingSpec, rolling_forecasts
from quant_research.vol.evaluate import (
    LOSSES,
    diebold_mariano,
    empirical_optimal_scale,
    loss,
    model_confidence_set,
    optimal_scale,
    realised_target,
)
from quant_research.vol.simulate import GarchSpec, oracle, simulate_garch

HORIZONS = (1, 5, 22)
RANK_HORIZONS = (1, 22)
GARCH_T = GarchSpec("garch", omega=2e-6, alpha=0.08, beta=0.90, nu=6.0)
GJR_T = GarchSpec("gjr", omega=2e-6, alpha=0.03, gamma=0.08, beta=0.90, nu=6.0)
TRAIN, TEST = 1000, 2500  # four years to fit, ten years out of sample
SIM_REFIT = 250  # refit yearly in the simulation to keep the run short
MCS_SIZE = 0.10
ALPHA = 0.05
CANDIDATES = ("Oracle", "Oracle x 0.5", "GARCH-t", "GJR-t", "EWMA", "Roll21")
LOSS_NAMES = tuple(LOSSES)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def scale_study(n: int = 200_000, seed: int = 110_000) -> pd.DataFrame:
    """Loss-minimising multiple of the true variance, closed form and simulated GARCH-t."""
    r, _ = simulate_garch(GARCH_T, n, _rng(seed))
    start = 500  # let the oracle's filter forget its start-up value
    f = oracle(GARCH_T).forecast(r, start, HORIZONS)
    y = pd.concat([realised_target(pd.Series(r), h) for h in HORIZONS], axis=1).to_numpy()[start:]
    keep = np.isfinite(y).all(axis=1)
    rows = []
    for name in LOSS_NAMES:
        for j, h in enumerate(HORIZONS):
            sim = empirical_optimal_scale(name, f[keep, j], y[keep, j])
            rows.append({"loss": name, "robust": LOSSES[name].robust, "horizon": h,
                         "closed_form": optimal_scale(name, h), "garch_t": sim})  # fmt: skip
    return pd.DataFrame(rows)


def _market(seed: int) -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    """One simulated GJR-t market and every candidate's out-of-sample forecasts."""
    r, _ = simulate_garch(GJR_T, TRAIN + TEST, _rng(seed))
    ret = pd.Series(r, index=pd.bdate_range("2000-01-03", periods=r.size))
    spec = RollingSpec(horizons=RANK_HORIZONS, min_train=TRAIN, refit_every=SIM_REFIT)
    truth = oracle(GJR_T).forecast(r, TRAIN - 1, RANK_HORIZONS)
    idx = ret.index[TRAIN - 1 :]
    fc = {
        "Oracle": pd.DataFrame(truth, index=idx, columns=list(RANK_HORIZONS)),
        "Oracle x 0.5": pd.DataFrame(0.5 * truth, index=idx, columns=list(RANK_HORIZONS)),
    }
    for label, model in (("GARCH-t", Garch("garch", "t")), ("GJR-t", Garch("gjr", "t")),
                         ("EWMA", Ewma()), ("Roll21", RollingMean())):  # fmt: skip
        fc[label] = rolling_forecasts(model, ret, spec).variance
    return ret, fc


def _one_run(seed: int, mcs_reps: int) -> list[dict[str, object]]:
    ret, fc = _market(seed)
    rows: list[dict[str, object]] = []
    for h in RANK_HORIZONS:
        y = realised_target(ret, h).loc[fc["Oracle"].index]
        ok = y.notna().to_numpy()  # the last h origins have no full target yet
        f = {k: v[h].to_numpy()[ok] for k, v in fc.items()}
        yv = y.to_numpy()[ok]
        for name in LOSS_NAMES:
            losses = pd.DataFrame({k: loss(name, f[k], yv) for k in CANDIDATES})
            row: dict[str, object] = {"seed": seed, "horizon": h, "loss": name,
                                      "winner": str(losses.mean().idxmin())}  # fmt: skip
            dm = diebold_mariano(losses["GARCH-t"], losses["GJR-t"], horizon=h)
            row["dm_gjr_better"] = dm.p_value < ALPHA and dm.mean_diff > 0
            row["dm_garch_better"] = dm.p_value < ALPHA and dm.mean_diff < 0
            if LOSSES[name].robust:
                mcs = model_confidence_set(losses, MCS_SIZE, h, mcs_reps, seed)
                row.update({f"mcs_{k}": k in mcs.included for k in CANDIDATES})
            rows.append(row)
    return rows


def ranking_study(reps: int = 100, mcs_reps: int = 500, seed: int = 111_000) -> pd.DataFrame:
    """One row per (market, horizon, loss): the winner, DM verdicts and MCS membership."""
    rows: list[dict[str, object]] = []
    for s in range(reps):
        rows.extend(_one_run(seed + s, mcs_reps))
    return pd.DataFrame(rows)


def win_shares(rank: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Share of markets in which each candidate has the lowest average loss."""
    d = rank[rank["horizon"] == horizon]
    out = pd.DataFrame(index=pd.Index(list(CANDIDATES), name="forecast"))
    for name in LOSS_NAMES:
        w = d[d["loss"] == name]["winner"].value_counts(normalize=True)
        tag = "" if LOSSES[name].robust else " (not robust)"
        out[f"{name}{tag}"] = [float(w.get(c, 0.0)) for c in CANDIDATES]
    return out


def tests_table(rank: pd.DataFrame) -> pd.DataFrame:
    """DM rejection shares (GJR vs GARCH) and MCS membership, robust losses only."""
    out: dict[str, list[float]] = {}
    labels = ["DM: GJR-t significantly better", "DM: GARCH-t significantly better"]
    labels += [f"MCS keeps {c}" for c in CANDIDATES]
    for h in RANK_HORIZONS:
        for name in (n for n in LOSS_NAMES if LOSSES[n].robust):
            d = rank[(rank["horizon"] == h) & (rank["loss"] == name)]
            vals = [float(d["dm_gjr_better"].mean()), float(d["dm_garch_better"].mean())]
            vals += [float(d[f"mcs_{c}"].mean()) for c in CANDIDATES]
            out[f"{name}, {h}d"] = vals
    return pd.DataFrame(out, index=pd.Index(labels, name="share of markets"))


def dm_size_study(reps: int = 1000, n: int = TEST - 22, seed: int = 112_000) -> pd.DataFrame:
    """How often DM rejects at 5% when two forecasts are equally good.

    1 day: independent loss differences. 22 days: differences built as a moving sum of 22
    shocks, the overlap that 22-day targets create. Both have mean zero, so every rejection
    is a false one.
    """
    g = _rng(seed)
    out = {}
    for h in RANK_HORIZONS:
        rej = 0
        for _ in range(reps):
            d = np.convolve(g.standard_normal(n + h - 1), np.ones(h), mode="valid")
            rej += diebold_mariano(d, np.zeros(n), horizon=h).p_value < ALPHA
        out[f"{h} day{'s' if h > 1 else ''}"] = rej / reps
    return pd.DataFrame({"false rejections at 5%": out})
