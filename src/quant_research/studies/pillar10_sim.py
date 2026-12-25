"""Pillar 10 step 10.2: how much do estimated allocations lose against the true optimum?

The DeMiguel, Garlappi and Uppal (2009) experiment on a stylised market with known means and
covariance (``portfolio.simulate``): draw an estimation window of M monthly returns, build each
method's weights from it, and value those weights with the true parameters. Repeated for many
windows and window lengths. The reference is the true long-only maximum Sharpe portfolio.

Every method sees the same window in a given (length, repetition) cell, so differences between
methods are not sampling noise between cells. Seeds are fixed per cell.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_research.portfolio.allocators import (
    Allocator,
    MeanVariance,
    MinimumVariance,
    standard_methods,
)
from quant_research.portfolio.errors import OptimisationError
from quant_research.portfolio.simulate import (
    TrueMarket,
    certainty_equivalent,
    simulate_returns,
    stylised_market,
    true_sharpe,
    turnover,
)
from quant_research.portfolio.weights import max_sharpe, mean_variance

log = logging.getLogger(__name__)

SEED = 20261225
WINDOWS = (24, 60, 120, 240, 600, 1200, 3000, 6000)  # months
REPS = 200
RISK_AVERSION = 5.0
BENCHMARK = "1/N"
SAMPLE_MV = "sample mean-variance"


@dataclass(frozen=True)
class SimConfig:
    windows: tuple[int, ...] = WINDOWS
    reps: int = REPS
    seed: int = SEED
    risk_aversion: float = RISK_AVERSION


def long_only_methods() -> tuple[Allocator, ...]:
    """The eight agreed methods plus plug-in sample mean-variance, the textbook reference."""
    return (*standard_methods(), MeanVariance(SAMPLE_MV, "sample", "sample"))


def unconstrained_methods() -> tuple[Allocator, ...]:
    """Short-selling versions of the methods that have one (a sensitivity, not a trial)."""
    return (
        MinimumVariance("min variance (sample)", "sample", long_only=False),
        MinimumVariance("min variance (Ledoit-Wolf)", "ledoit_wolf", long_only=False),
        MeanVariance("shrunk mean-variance", "ledoit_wolf", "bayes_stein", long_only=False),
        MeanVariance(SAMPLE_MV, "sample", "sample", long_only=False),
    )


def _cell(market: TrueMarket, methods: tuple[Allocator, ...], window: int, rep: int,
          cfg: SimConfig) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:  # fmt: skip
    x = simulate_returns(market, window, np.random.default_rng([cfg.seed, window, rep]))
    rows, weights = [], {}
    for m in methods:
        try:
            w = m.weights(x)
        except OptimisationError as exc:  # recorded and counted in the report, never hidden
            log.warning("%s failed at window %d rep %d: %s", m.name, window, rep, exc)
            rows.append({"window": window, "rep": rep, "method": m.name, "failed": True})
            continue
        weights[m.name] = w
        rows.append({"window": window, "rep": rep, "method": m.name, "failed": False,
                     "sharpe": true_sharpe(w, market),
                     "ce": certainty_equivalent(w, market, cfg.risk_aversion),
                     "max_weight": float(np.abs(w).max()),
                     "gross": float(np.abs(w).sum())})  # fmt: skip
    return rows, weights


def run_grid(methods: tuple[Allocator, ...], cfg: SimConfig,
             market: TrueMarket | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """One row per (window, rep, method) with the true Sharpe and certainty equivalent, and a
    table of the mean turnover between consecutive (independent) windows."""
    mk = market or stylised_market()
    rows: list[dict[str, object]] = []
    turn: list[dict[str, object]] = []
    for window in cfg.windows:
        prev: dict[str, np.ndarray] = {}
        for rep in range(cfg.reps):
            r, w = _cell(mk, methods, window, rep, cfg)
            rows += r
            for name in w.keys() & prev.keys():
                turn.append({"window": window, "method": name,
                             "turnover": turnover(w[name], prev[name])})  # fmt: skip
            prev = w
    runs = pd.DataFrame(rows)
    stab = pd.DataFrame(turn).groupby(["window", "method"], sort=False)["turnover"].mean()
    return runs, stab.reset_index()


def truth(market: TrueMarket | None = None, risk_aversion: float = RISK_AVERSION) -> pd.Series:
    """Values of the true optimum portfolios: long-only max Sharpe (the reference), long-only
    mean-variance at the study's risk aversion, and the unconstrained tangency Sharpe."""
    mk = market or stylised_market()
    ms = max_sharpe(mk.mean, mk.cov)
    mv = mean_variance(mk.mean, mk.cov, risk_aversion)
    tan = max_sharpe(mk.mean, mk.cov, long_only=False)
    return pd.Series({
        "mean-variance Sharpe, long only": true_sharpe(mv, mk),
        "max Sharpe, long only": true_sharpe(ms, mk),
        "max Sharpe, unconstrained": true_sharpe(tan, mk),
        "mean-variance CE, long only": certainty_equivalent(mv, mk, risk_aversion),
        "1/N Sharpe": true_sharpe(np.full(len(mk.mean), 1 / len(mk.mean)), mk),
        "1/N CE": certainty_equivalent(np.full(len(mk.mean), 1 / len(mk.mean)), mk,
                                       risk_aversion),
    })  # fmt: skip


def summary(runs: pd.DataFrame, stab: pd.DataFrame, ref: pd.Series, window: int) -> pd.DataFrame:
    """Per method at one window length: mean and 10th / 90th percentile true Sharpe, mean
    shortfall against the true long-only max Sharpe, share of windows beating 1/N, CE loss
    against the true mean-variance optimum (annual %), turnover between windows."""
    d = runs[(runs["window"] == window) & ~runs["failed"].astype(bool)]
    bench = d[d["method"] == BENCHMARK].set_index("rep")["sharpe"]
    out = {}
    for name, g in d.groupby("method", sort=False):
        s = g.set_index("rep")["sharpe"]
        out[name] = {
            "mean Sharpe": s.mean(),
            "10th pct": s.quantile(0.1),
            "90th pct": s.quantile(0.9),
            "shortfall vs optimum": ref["max Sharpe, long only"] - s.mean(),
            "beats 1/N": float((s > bench.reindex(s.index) + 1e-12).mean()),
            "gross": g["gross"].mean(),
            "max weight": g["max_weight"].mean(),
            "CE loss, % a year": 100 * (ref["mean-variance CE, long only"] - g["ce"].mean()),
            "turnover": float(stab[(stab["window"] == window) & (stab["method"] == name)]
                              ["turnover"].iloc[0]),
        }  # fmt: skip
    return pd.DataFrame(out).T.rename_axis("method")


def mean_sharpe_by_window(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean true Sharpe, rows = method, columns = window length in months."""
    d = runs[~runs["failed"].astype(bool)]
    table = d.pivot_table(index="method", columns="window", values="sharpe", aggfunc="mean")
    order = list(dict.fromkeys(d["method"]))
    return table.loc[order]


def first_window_beating(table: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.Series:
    """Shortest window (months) at which each method's mean Sharpe beats the benchmark's and
    stays ahead at every longer window; NaN if it never does on the grid."""
    out = {}
    for name, row in table.drop(index=benchmark).iterrows():
        ahead = (row > table.loc[benchmark]).to_numpy()
        tail_ok = np.flip(np.logical_and.accumulate(np.flip(ahead)))
        hits = [w for w, ok in zip(table.columns, tail_ok, strict=True) if ok]
        out[name] = float(hits[0]) if hits else np.nan
    return pd.Series(out, name="months")


def summary_all(runs: pd.DataFrame, stab: pd.DataFrame, ref: pd.Series) -> pd.DataFrame:
    """``summary`` for every window length, stacked, with failure counts."""
    parts = []
    for window in sorted(runs["window"].unique()):
        s = summary(runs, stab, ref, int(window)).reset_index()
        fails = runs[runs["window"] == window].groupby("method", sort=False)["failed"].sum()
        s["failures"] = s["method"].map(fails).fillna(0).astype(int)
        s.insert(0, "window", int(window))
        parts.append(s)
    return pd.concat(parts, ignore_index=True)
