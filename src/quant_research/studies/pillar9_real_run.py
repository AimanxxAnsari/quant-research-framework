"""Pillar 9 real-data study: the work done for one portfolio (run in parallel, one process each).

For each portfolio: the five registered forecasts (and two exploratory GARCH variants), the
confirmatory tests H1 to H4 (pre-registration section 5) and the per-portfolio exploratory
tables (section 6). Nothing here adjusts for multiple testing; ``pillar9_real`` does that.

Runs:
    registered   GARCH(1,1)-t, boundary fits rejected (confirmatory)
    boundary     GARCH(1,1)-t, boundary fits accepted (persistence >= 0.999; exploratory)
    egarch       EGARCH(1,1)-t in place of GARCH-t (exploratory)

The evaluation sample of a run is every target day on which all five of its methods have a
forecast, minus the constructed 30-year window for portfolios that hold the 30-year index.
Before and after 2008 splits at 2008-01-01, as Pillar 11 did.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_research.risk import backtests as bt
from quant_research.risk import predictive as pr
from quant_research.risk.base import ES_LEVEL, VAR_LEVEL, RiskForecast
from quant_research.risk.closed_form import sample_var_es
from quant_research.risk.horizon import garch_h_day_sums
from quant_research.risk.measures import (
    BlockLaw,
    EwmaNormal,
    FilteredHistorical,
    GarchEvt,
    GarchParametric,
    HistoricalSimulation,
)
from quant_research.risk.stress import STRESS_WINDOWS, window_result
from quant_research.studies import pillar9_real_data as d
from quant_research.vol.garch import Garch

log = logging.getLogger(__name__)

METHODS = ("HS-250", "EWMA-N", "GARCH-t", "FHS", "GARCH-EVT")
GARCH_METHODS = METHODS[2:]
BENCHMARK = METHODS[0]
RUNS: dict[str, Garch] = {
    "registered": Garch("garch", "t"),
    "boundary": Garch("garch", "t", accept_boundary=True),
    "egarch": Garch("egarch", "t"),
}
SPLIT = pd.Timestamp("2008-01-01")


@dataclass(frozen=True)
class Task:
    """One portfolio: its name, position in ``PORTFOLIOS`` (for the seed) and returns."""

    name: str
    index: int
    returns: pd.Series
    runs: tuple[str, ...] = tuple(RUNS)


@dataclass(frozen=True)
class MethodRun:
    """A method's forecast, and for GARCH methods the law behind each block of rows."""

    forecast: RiskForecast
    laws: tuple[BlockLaw, ...] = ()


def forecasts(x: np.ndarray, garch: Garch) -> dict[str, MethodRun]:
    """The five methods, first forecast after ``MIN_TRAIN`` returns."""
    start = d.MIN_TRAIN
    out = {
        METHODS[0]: MethodRun(HistoricalSimulation(d.HS_WINDOW).forecast(x, start)),
        METHODS[1]: MethodRun(EwmaNormal(0.94, d.HS_WINDOW).forecast(x, start)),
    }
    for name, measure in zip(
        GARCH_METHODS,
        (GarchParametric(garch), FilteredHistorical(garch), GarchEvt(garch)),
        strict=True,
    ):
        fc, laws = measure.forecast_with_laws(x, start)
        out[name] = MethodRun(fc, laws)
    return out


def evaluation_rows(runs: dict[str, MethodRun], keep: np.ndarray) -> np.ndarray:
    """Rows on which every method has a forecast and the target day may be scored."""
    ok = keep.copy()
    for m in runs.values():
        f = m.forecast
        ok &= np.isfinite(f.var99) & np.isfinite(f.var975) & np.isfinite(f.es975)
    return np.flatnonzero(ok)


def _law(method: str, b: BlockLaw) -> pr.Law:
    if method == "GARCH-t":
        return pr.StudentLaw(b.fitted.params["nu"])
    if method == "FHS":
        return pr.EmpiricalLaw(b.residuals)
    return pr.EvtLaw(b.residuals, 0.10)


def law_blocks(method: str, run: MethodRun, rows: np.ndarray) -> list[pr.LawBlock]:
    """Each GARCH block's law, on positions of the evaluation sample."""
    if not run.laws:
        return [pr.LawBlock(0, rows.size, pr.NormalLaw())]
    out, pos = [], 0
    for b in run.laws:
        k = int(np.sum((rows >= b.lo) & (rows < b.hi)))
        if k:
            out.append(pr.LawBlock(pos, pos + k, _law(method, b)))
            pos += k
    return out


def z2_null(method: str, run: MethodRun, x: np.ndarray, rows: np.ndarray,
            rng: np.random.Generator) -> np.ndarray:  # fmt: skip
    f = run.forecast
    if method == BENCHMARK:
        return pr.hs_z2_null(x, d.HS_WINDOW, f.start + rows, f.var975[rows], f.es975[rows],
                             ES_LEVEL, d.Z2_SIMS, rng)  # fmt: skip
    return pr.z2_null_blocks(law_blocks(method, run, rows), ES_LEVEL, d.Z2_SIMS, rng)


def coverage_row(method: str, run: MethodRun, x: np.ndarray, rows: np.ndarray,
                 rng: np.random.Generator) -> dict[str, float]:  # fmt: skip
    """H1 (with its parts), H2 and H3 for one method."""
    f = run.forecast
    r = x[f.start + rows]
    v99, v975, es = f.var99[rows], f.var975[rows], f.es975[rows]
    h = bt.hits(r, v99)
    cc = bt.christoffersen_cc(h, VAR_LEVEL)
    dq_sim = bt.dq_test_simulated(r, v99, VAR_LEVEL, rng, sims=d.DQ_SIMS)
    z2 = bt.z2_stat(r, v975, es, ES_LEVEL)
    refits = f.refits
    return {
        "days": float(rows.size),
        "breaches": float(h.sum()),
        "rate": float(h.mean()),
        "kupiec_p": bt.kupiec(h, VAR_LEVEL).p_value,
        "ind_p": bt.christoffersen_independence(h).p_value,
        "cc_stat": cc.stat,
        "cc_p": cc.p_value,
        "dq_stat": dq_sim.stat,
        "dq_chi2_p": bt.dq_test(r, v99, VAR_LEVEL).p_value,
        "dq_p": dq_sim.p_value,
        "z2": z2,
        "z2_p": bt.z2_test(z2, z2_null(method, run, x, rows, rng)),
        "breaches_975": float(bt.hits(r, v975).sum()),
        "refits": float(len(refits)),
        "failed_refits": float(sum(rec.failed for rec in refits)),
    }


def fz0_rows(
    runs: dict[str, MethodRun], x: np.ndarray, rows: np.ndarray
) -> list[dict[str, object]]:
    """H4: each method against historical simulation (mean_diff > 0: the method scores better)."""
    hs = runs[BENCHMARK].forecast
    r = x[hs.start + rows]
    out: list[dict[str, object]] = []
    for name in METHODS[1:]:
        f = runs[name].forecast
        res = bt.fz0_compare(r, (hs.var975[rows], hs.es975[rows]),
                             (f.var975[rows], f.es975[rows]), ES_LEVEL)  # fmt: skip
        out.append({"method": name, "mean_diff": res.mean_diff, "stat": res.stat,
                    "p_value": res.p_value, "lags": res.lags})  # fmt: skip
    return out


# ------------------------------------------------------------------ exploratory, per portfolio


def traffic_lights(runs: dict[str, MethodRun], x: np.ndarray, rows: np.ndarray,
                   dates: pd.DatetimeIndex) -> list[dict[str, object]]:  # fmt: skip
    start = d.MIN_TRAIN
    years = dates[start + rows].year
    out: list[dict[str, object]] = []
    for name, m in runs.items():
        h = bt.hits(x[start + rows], m.forecast.var99[rows])
        for y in np.unique(years):
            sel = years == y
            out.append({"method": name, "year": int(y), "days": int(sel.sum()),
                        "breaches": int(h[sel].sum()),
                        "zone": bt.traffic_light(int(h[sel].sum()), int(sel.sum()))})  # fmt: skip
    return out


def _periods(target_dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    decade = (target_dates.year // 10) * 10
    out = {f"{dec}s": np.asarray(decade == dec) for dec in np.unique(decade)}
    out["before 2008"] = np.asarray(target_dates < SPLIT)
    out["from 2008"] = np.asarray(target_dates >= SPLIT)
    return out


def splits(runs: dict[str, MethodRun], x: np.ndarray, rows: np.ndarray,
           dates: pd.DatetimeIndex) -> list[dict[str, object]]:  # fmt: skip
    """Breach rates, coverage p-values, Z2 and the FZ0 gap to HS by decade and around 2008."""
    start = d.MIN_TRAIN
    r_all = x[start + rows]
    hs = runs[BENCHMARK].forecast
    hs_loss = bt.fz0_loss(r_all, hs.var975[rows], hs.es975[rows], ES_LEVEL)
    out: list[dict[str, object]] = []
    for period, sel in _periods(dates[start + rows]).items():
        if sel.sum() < 2:
            continue
        r = r_all[sel]
        for name, m in runs.items():
            f = m.forecast
            v99, v975, es = f.var99[rows][sel], f.var975[rows][sel], f.es975[rows][sel]
            h = bt.hits(r, v99)
            loss = bt.fz0_loss(r, v975, es, ES_LEVEL)
            out.append({"method": name, "period": period, "days": int(sel.sum()),
                        "breaches": int(h.sum()), "rate": float(h.mean()),
                        "kupiec_p": bt.kupiec(h, VAR_LEVEL).p_value,
                        "cc_p": bt.christoffersen_cc(h, VAR_LEVEL).p_value,
                        "z2": bt.z2_stat(r, v975, es, ES_LEVEL),
                        "fz0_minus_hs": float(np.mean(loss - hs_loss[sel]))})  # fmt: skip
    return out


def stress_rows(
    returns: pd.Series, runs: dict[str, MethodRun], rows: np.ndarray
) -> list[dict[str, object]]:
    """Each registered stress window: the portfolio's loss and every method's breaches."""
    start = d.MIN_TRAIN
    dates = pd.DatetimeIndex(returns.index)
    x = returns.to_numpy()
    target = dates[start + rows]
    out: list[dict[str, object]] = []
    for w in STRESS_WINDOWS:
        lo, hi = pd.Timestamp(w.start), pd.Timestamp(w.end)
        if dates[0] > lo or dates[-1] < hi:
            continue  # the window is not fully covered by this portfolio
        res = window_result(returns, w)
        inside = (target >= lo) & (target <= hi)
        row: dict[str, object] = {"window": w.name, "days": res.days, "total_loss": res.total_loss,
                                  "worst_day": res.worst_day, "max_drawdown": res.max_drawdown,
                                  "scored_days": int(inside.sum())}  # fmt: skip
        for name, m in runs.items():
            v = m.forecast.var99[rows][inside]
            row[f"breaches {name}"] = int(np.sum(x[start + rows][inside] < -v))
        out.append(row)
    return out


def ten_day(runs: dict[str, MethodRun], x: np.ndarray, rows: np.ndarray,
            rng: np.random.Generator) -> list[dict[str, object]]:  # fmt: skip
    """Non-overlapping 10-day blocks of scored days: square-root-of-time VaR of every method
    and, for the GARCH methods, 10-day VaR simulated forward from the fit in force."""
    h = d.TEN_DAY
    start = d.MIN_TRAIN
    scored = np.zeros(x.size - start, dtype=bool)
    scored[rows] = True
    origins: list[int] = []
    k = int(rows[0])
    while k + h <= scored.size:
        if scored[k : k + h].all():
            origins.append(k)
            k += h
        else:
            k += 1
    o = np.array(origins)
    sums = np.array([x[start + i : start + i + h].sum() for i in o])
    out: list[dict[str, object]] = []
    for name, m in runs.items():
        f = m.forecast
        rule = math.sqrt(h) * f.var99[o]
        _ten_day_row(out, name, "square-root-of-time", sums, rule, rule)
        if not m.laws:
            continue
        sim = np.array([_sim_var(name, m, int(i), rng) for i in o])
        _ten_day_row(out, name, "simulated", sums, sim, rule)
    return out


def _sim_var(method: str, m: MethodRun, row: int, rng: np.random.Generator) -> float:
    b = next(b for b in m.laws if b.lo <= row < b.hi)
    law = _law(method, b)
    sigma = m.forecast.var99[row] / law.var_es(VAR_LEVEL)[0]
    z = law.sample(rng, (d.TEN_DAY_SIMS, d.TEN_DAY))
    return sample_var_es(garch_h_day_sums(b.fitted.params, sigma**2, z), VAR_LEVEL)[0]


def _ten_day_row(out: list[dict[str, object]], method: str, kind: str, sums: np.ndarray,
                 var: np.ndarray, rule: np.ndarray) -> None:  # fmt: skip
    hit = (sums < -var).astype(np.int64)
    out.append({"method": method, "kind": kind, "blocks": int(sums.size),
                "breaches": int(hit.sum()), "rate": float(hit.mean()),
                "kupiec_p": bt.kupiec(hit, VAR_LEVEL).p_value,
                "ratio_to_rule": float(np.mean(var / rule))})  # fmt: skip


# ------------------------------------------------------------------ driver


def _tag(rows: Sequence[dict[str, object]], **cols: object) -> pd.DataFrame:
    return pd.DataFrame([{**cols, **r} for r in rows])


def forecast_frame(name: str, run: str, runs: dict[str, MethodRun],
                   dates: pd.DatetimeIndex) -> pd.DataFrame:  # fmt: skip
    """Daily forecasts in long form, dated by target day (written to the data folder)."""
    parts = []
    for method, m in runs.items():
        f = m.forecast
        parts.append(pd.DataFrame({"portfolio": name, "run": run, "method": method,
                                   "target_day": dates[f.start :], "var99": f.var99,
                                   "var975": f.var975, "es975": f.es975}))  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def portfolio_job(task: Task) -> dict[str, pd.DataFrame]:
    """Every per-portfolio result for every requested run."""
    x = task.returns.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(task.returns.index)
    keep = d.scoring_mask(task.name, dates[d.MIN_TRAIN :])
    out: dict[str, list[pd.DataFrame]] = {}

    def add(key: str, df: pd.DataFrame) -> None:
        out.setdefault(key, []).append(df)

    for j, run in enumerate(task.runs):
        rng = np.random.default_rng([d.SEED, task.index, j])
        log.info("%s: %s forecasts", task.name, run)
        runs = forecasts(x, RUNS[run])
        rows = evaluation_rows(runs, keep)
        first, last = dates[d.MIN_TRAIN + rows[0]], dates[d.MIN_TRAIN + rows[-1]]
        cov = [{"method": n, **coverage_row(n, m, x, rows, rng)} for n, m in runs.items()]
        add("coverage", _tag(cov, portfolio=task.name, run=run, first=f"{first:%Y-%m-%d}",
                             last=f"{last:%Y-%m-%d}"))  # fmt: skip
        add("fz0", _tag(fz0_rows(runs, x, rows), portfolio=task.name, run=run))
        add("forecasts", forecast_frame(task.name, run, runs, dates))
        if run != "registered":
            continue
        add("traffic_light", _tag(traffic_lights(runs, x, rows, dates), portfolio=task.name))
        add("splits", _tag(splits(runs, x, rows, dates), portfolio=task.name))
        add("stress_windows", _tag(stress_rows(task.returns, runs, rows), portfolio=task.name))
        add("ten_day", _tag(ten_day(runs, x, rows, rng), portfolio=task.name))
    log.info("%s: done", task.name)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
