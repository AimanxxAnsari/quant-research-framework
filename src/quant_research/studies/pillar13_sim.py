"""Pillar 13 step 13.3: what regime models can and cannot do, measured on simulated markets.

Four markets, each simulated ``reps`` times with fixed seeds:

* ``regimes``: the Pillar 5 two-state generator (calm and turbulent states that differ in mean
  and volatility; ``validation.synthetic.regime_switching`` defaults).
* ``vol regimes``: the same chain, but both states have the same mean, so only volatility
  switches (closer to what Ang and Timmermann 2012 report for real assets).
* ``GARCH``: GARCH(1,1) with t(6) errors and no regimes at all (``vol.simulate``).
* ``constant``: normal returns with constant volatility (used for the "regimes found" count).

On each path the two-state model is refitted on an expanding window every 21 days
(``regimes.realtime``, ADR-0081). From the out-of-sample days we measure how late the filtered
probabilities are against the smoothed ones, how often a "regime" is found where none exists,
and what exposure rules built on each signal earn after costs.

Exposure rules (weight set at the close of day t, earned on day t+1, 1 bp one-way cost):

* buy and hold: weight 1;
* regime targeting (the proposal in ADR-0080): Pillar 11's weight min(4, sigma* / sigma_hat)
  with sigma_hat^2 = 252 * sum_j P(s_{t+1} = j | F_t) (sigma_j^2 + mu_j^2);
* GARCH-t targeting: the same rule with the Pillar 11 GARCH(1,1)-t forecast, refitted every
  21 days; EWMA targeting: the same with the EWMA forecast;
* binary regime: weight 1 when P(turbulent tomorrow) < 0.5, else 0;
* binary threshold: weight 1 when the EWMA volatility is at or below its expanding median,
  else 0 (``regimes.threshold``).

sigma* is the annualised volatility of the first ``min_train`` returns, as in Pillar 11.
"""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_research.errors import InvalidParameterError
from quant_research.regimes import (
    EMConfig,
    MarkovSwitchingParams,
    RefitSpec,
    fit_markov_switching,
    hamilton_filter,
    kim_smoother,
    realtime_probabilities,
)
from quant_research.regimes.base import RegimeEstimationError
from quant_research.regimes.evaluate import accuracy, detection_delays, switches
from quant_research.regimes.threshold import vol_threshold
from quant_research.validation.synthetic import regime_switching
from quant_research.vol import Ewma, Garch, RollingSpec, rolling_forecasts
from quant_research.vol.simulate import GarchSpec, simulate_garch
from quant_research.vol.targeting import metrics, run_targeting, target_weights

log = logging.getLogger(__name__)

SCENARIOS = ("regimes", "vol regimes", "GARCH", "constant")
TRADED = ("regimes", "vol regimes", "GARCH")  # the constant market is only used for BIC
RULES = ("buy and hold", "regime targeting", "GARCH-t targeting", "EWMA targeting",
         "binary regime", "binary threshold")  # fmt: skip
METHODS = ("filtered, true parameters", "filtered, real time", "smoothed, full sample")
MEANS, VOLS = (0.0005, -0.001), (0.007, 0.02)
TRANSITION = ((0.99, 0.01), (0.03, 0.97))
EQUAL_MEAN = 0.000125  # the regimes market's long-run daily mean, given to both states
GARCH_MEAN = 0.000125  # the same drift, so Sharpe ratios are comparable across markets
COST = 1e-4  # one-way cost per unit of notional (Pillar 11's FX cost)
CAP = 4.0
WINDOW = (10, 30)  # days before and after a switch in the event study
BIC_ITER = 200  # EM crawls on data with no regimes; the likelihood is close enough by then


@dataclass(frozen=True)
class SimConfig:
    """Size of the study. The defaults are the published run; tests use smaller ones."""

    reps: int = 40
    n_days: int = 3000
    min_train: int = 1000
    refit_every: int = 21
    seed: int = 13_000
    workers: int | None = None


def simulate(scenario: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Returns and (when the market has them) the true states."""
    rng = np.random.default_rng(seed)
    if scenario == "regimes":
        x, s = regime_switching(n, rng, MEANS, VOLS, TRANSITION)
        return x, s
    if scenario == "vol regimes":
        x, s = regime_switching(n, rng, (EQUAL_MEAN, EQUAL_MEAN), VOLS, TRANSITION)
        return x, s
    if scenario == "GARCH":
        x, _ = simulate_garch(GarchSpec(), n, rng)
        return x + GARCH_MEAN, None
    if scenario == "constant":
        return rng.normal(GARCH_MEAN, 0.01, n), None
    raise InvalidParameterError(f"unknown scenario {scenario!r}")


def _true_params(scenario: str) -> MarkovSwitchingParams:
    means = MEANS if scenario == "regimes" else (EQUAL_MEAN, EQUAL_MEAN)
    return MarkovSwitchingParams(np.array(means), np.array(VOLS), np.array(TRANSITION))


def _bic_row(x: np.ndarray) -> dict[str, float]:
    one = fit_markov_switching(x, EMConfig(k=1))
    try:
        two = fit_markov_switching(x, EMConfig(k=2, max_iter=BIC_ITER))
    except RegimeEstimationError:
        return {"bic_two": 0.0, "sigma_ratio": float("nan"), "turbulent_days": float("nan")}
    p = two.params
    return {
        "bic_two": float(two.bic < one.bic),
        "sigma_ratio": float(p.sigmas[1] / p.sigmas[0]),
        "turbulent_days": float(p.expected_durations[1]),
    }


def _regime_variance(rt_next: pd.DataFrame, refits: pd.DataFrame, origins: pd.Index) -> np.ndarray:
    """sum_j P(s_{t+1} = j) (sigma_j^2 + mu_j^2) with the parameters in force at each origin."""
    par = refits.reindex(origins, method="ffill")
    second = np.column_stack([par[f"sigma{j}"] ** 2 + par[f"mu{j}"] ** 2 for j in (0, 1)])
    return np.asarray((rt_next.loc[origins].to_numpy() * second).sum(axis=1))


def _rule_weights(x: np.ndarray, cfg: SimConfig, rt_next: pd.DataFrame,
                  refits: pd.DataFrame) -> dict[str, np.ndarray]:  # fmt: skip
    """Weights at origins min_train - 1 .. n - 2 (each earns the next day's return)."""
    first, n = cfg.min_train - 1, x.size
    origins = pd.RangeIndex(first, n - 1)
    sigma_star = float(np.std(x[: cfg.min_train], ddof=1) * math.sqrt(252))
    idx = pd.bdate_range("2000-01-03", periods=n)
    garch = rolling_forecasts(
        Garch("garch", "t"), pd.Series(x, index=idx),
        RollingSpec(horizons=(1,), min_train=cfg.min_train, refit_every=cfg.refit_every),
    ).variance[1].to_numpy()[: origins.size]  # fmt: skip
    ewma = Ewma().fit(x).forecast(x, first, (1,))[: origins.size, 0]
    turb = vol_threshold(x).turbulent[first : n - 1]
    p_turb = rt_next.loc[origins, 1].to_numpy()
    return {
        "buy and hold": np.ones(origins.size),
        "regime targeting": target_weights(
            _regime_variance(rt_next, refits, origins), sigma_star, CAP
        ),  # fmt: skip
        "GARCH-t targeting": target_weights(garch, sigma_star, CAP),
        "EWMA targeting": target_weights(ewma, sigma_star, CAP),
        "binary regime": (p_turb < 0.5).astype(np.float64),
        "binary threshold": 1.0 - turb,
    }


def _rule_rows(x: np.ndarray, cfg: SimConfig, rt_next: pd.DataFrame,
               refits: pd.DataFrame) -> list[dict[str, float | str]]:  # fmt: skip
    nxt = np.expm1(x[cfg.min_train :])  # simple return earned the day after each origin
    rows: list[dict[str, float | str]] = []
    for rule, w in _rule_weights(x, cfg, rt_next, refits).items():
        run = run_targeting(w, nxt, COST)
        m = metrics(run.returns, run, CAP)
        keep = {k: m[k] for k in ("sharpe", "vol_of_vol", "max_dd_matched", "turnover")}
        rows.append({"rule": rule, **keep, "invested": float(np.mean(w > 0))})
    return rows


def _delay_rows(probs: dict[str, np.ndarray], states: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for method, p in probs.items():
        for sw, d in detection_delays(p, states):
            direction = "calm to turbulent" if sw.new == 1 else "turbulent to calm"
            rows.append({"method": method, "direction": direction, "delay": d})
    return rows


def _event_rows(probs: dict[str, np.ndarray], states: np.ndarray) -> list[dict[str, object]]:
    before, after = WINDOW
    ups = [w.day for w in switches(states, min_spell=10) if w.new == 1]
    ups = [d for d in ups if d - before >= 0 and d + after < states.size]
    rows: list[dict[str, object]] = []
    for method, p in probs.items():
        for d in ups:
            for lag in range(-before, after + 1):
                rows.append({"method": method, "lag": lag, "p": float(p[d + lag, 1])})
    return rows


def run_path(scenario: str, seed: int, cfg: SimConfig) -> dict[str, list[dict[str, object]]]:
    """Everything measured on one simulated path, as lists of table rows."""
    x, states = simulate(scenario, cfg.n_days, seed)
    tag = {"scenario": scenario, "seed": seed}
    out: dict[str, list[dict[str, object]]] = {"paths": [], "delays": [], "events": [], "rules": []}
    path_row: dict[str, object] = {**tag, **_bic_row(x)}
    if scenario in TRADED:
        spec = RefitSpec(min_train=cfg.min_train, refit_every=cfg.refit_every)
        rt = realtime_probabilities(pd.Series(x), spec)
        path_row["failed_refits"] = rt.failed_refits
        out["rules"] = [{**tag, **r} for r in _rule_rows(x, cfg, rt.next_day, rt.refits)]
        if states is not None:
            oos = slice(cfg.min_train - 1, None)
            true = _true_params(scenario)
            full = fit_markov_switching(x).params
            probs = {
                METHODS[0]: hamilton_filter(x, true).filtered[oos],
                METHODS[1]: rt.filtered.to_numpy(),
                METHODS[2]: kim_smoother(hamilton_filter(x, full), full).smoothed[oos],
            }
            s = states[oos]
            for method, p in probs.items():
                path_row[f"acc: {method}"] = accuracy(p, s)
            out["delays"] = [{**tag, **r} for r in _delay_rows(probs, s)]
            out["events"] = [{**tag, **r} for r in _event_rows(probs, s)]
    out["paths"] = [path_row]
    return out


def _quiet() -> None:
    # runs once in each worker process only, so the caller's logging is left alone
    logging.getLogger("quant_research").setLevel(logging.ERROR)


def _one(job: tuple[str, int, SimConfig]) -> dict[str, list[dict[str, object]]]:
    return run_path(*job)


def run_study(cfg: SimConfig | None = None) -> dict[str, pd.DataFrame]:
    """All paths of all markets (in parallel processes; seeds fix every result)."""
    cfg = cfg or SimConfig()
    jobs = [(sc, cfg.seed + 1000 * i + r, cfg) for i, sc in enumerate(SCENARIOS)
            for r in range(cfg.reps)]  # fmt: skip
    workers = cfg.workers if cfg.workers is not None else (os.cpu_count() or 1)
    if workers <= 1:
        results = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_quiet) as pool:
            results = list(pool.map(_one, jobs))
    tables: dict[str, pd.DataFrame] = {}
    for key in ("paths", "delays", "events", "rules"):
        tables[key] = pd.DataFrame([row for res in results for row in res[key]])
    return tables
