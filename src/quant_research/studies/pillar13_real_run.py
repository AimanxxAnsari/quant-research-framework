"""Pillar 13 real-data study: the work for one series (run in parallel, one process each).

Follows docs/projects/pillar-13/PREREGISTRATION.md sections 4 to 7:

* two- and three-state Markov-switching models refitted every 21 days on an expanding window
  from the first 1,000 returns, decisions from next-day filtered probabilities only;
* GARCH-t and EWMA 1-day forecasts on the same schedule, and the EWMA volatility threshold;
* six rules at the close of day t, earned on day t+1, with Pillar 11's costs at 0x to 3x;
* H1 and H2 (two states, 1x costs) and the exploratory comparisons, by the paired stationary
  bootstrap of the Sharpe difference;
* change points and smoothed probabilities for description only.

``period="full"`` evaluates every rule return dated before the holdout start;
``period="holdout"`` (only after the holdout guard has passed) evaluates the ones on or after.
"""

from __future__ import annotations

import logging
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from quant_research.data.settings import Settings, load_settings
from quant_research.errors import InvalidParameterError
from quant_research.regimes import (
    EMConfig,
    RefitSpec,
    fit_markov_switching,
    hamilton_filter,
    kim_smoother,
    realtime_probabilities,
)
from quant_research.regimes.base import RegimeEstimationError
from quant_research.regimes.changepoints import BocpdConfig, bocpd, pelt
from quant_research.regimes.realtime import RealTimeRegimes
from quant_research.regimes.threshold import vol_threshold
from quant_research.studies import pillar11_real_data as p11
from quant_research.studies import pillar13_real_data as d
from quant_research.vol import Ewma, Garch, RollingSpec, rolling_forecasts
from quant_research.vol.targeting import (
    metrics,
    run_targeting,
    sharpe,
    sharpe_difference,
    target_weights,
)

log = logging.getLogger(__name__)
Period = Literal["full", "holdout"]

Runs = dict[tuple[int, str, float], np.ndarray]
RULES = ("buy and hold", "regime targeting", "GARCH-t targeting", "EWMA targeting",
         "binary regime", "binary threshold")  # fmt: skip
REGIME_RULES = ("regime targeting", "binary regime")
# (test id, regime rule, baseline, states, confirmatory)
TESTS = (
    ("H1", "regime targeting", "GARCH-t targeting", 2, True),
    ("H2", "binary regime", "binary threshold", 2, True),
    ("X3-H1", "regime targeting", "GARCH-t targeting", 3, False),
    ("X3-H2", "binary regime", "binary threshold", 3, False),
    ("X-EWMA", "regime targeting", "EWMA targeting", 2, False),
)


def regime_variance(rt: RealTimeRegimes, origins: pd.Index, k: int) -> pd.Series:
    """Next-day expected squared return, sum_j P(s_{t+1} = j) (sigma_j^2 + mu_j^2), with the
    parameters of the last refit at or before each origin (daily units)."""
    par = rt.refits.reindex(origins, method="ffill")
    second = np.column_stack([par[f"sigma{j}"] ** 2 + par[f"mu{j}"] ** 2 for j in range(k)])
    v = (rt.next_day.loc[origins].to_numpy() * second).sum(axis=1)
    return pd.Series(v, index=origins)


def _one_day(model: Garch | Ewma, r: pd.Series) -> pd.Series:
    spec = RollingSpec(horizons=(1,), min_train=d.MIN_TRAIN, refit_every=d.REFIT_EVERY)
    out = rolling_forecasts(model, r, spec)
    return out.variance[1].rename(model.name)


def signals(r: pd.Series) -> tuple[pd.DataFrame, dict[int, RealTimeRegimes], int]:
    """Every rule input at each close: variance forecasts and turbulence flags."""
    rts = {k: realtime_probabilities(r, RefitSpec(d.MIN_TRAIN, d.REFIT_EVERY,
                                                  em=EMConfig(k=k, seed=d.SEED)))
           for k in d.STATES}  # fmt: skip
    garch = Garch("garch", "t")
    g_out = rolling_forecasts(garch, r, RollingSpec((1,), d.MIN_TRAIN, d.REFIT_EVERY))
    sig = pd.DataFrame(index=r.index)
    sig["garch_t"] = g_out.variance[1]
    sig["ewma"] = _one_day(Ewma(), r)
    sig["threshold_turbulent"] = vol_threshold(r.to_numpy()).turbulent
    for k, rt in rts.items():
        sig[f"regime_var_{k}"] = regime_variance(rt, rt.next_day.index, k)
        sig[f"p_turbulent_{k}"] = rt.next_day[k - 1]  # highest-variance state
    return sig, rts, g_out.failed_refits


def weights(sig: pd.DataFrame, sigma_star: float, k: int) -> dict[str, np.ndarray]:
    """The registered weights; the regime rules use the k-state model."""
    n = len(sig)
    return {
        "buy and hold": np.ones(n),
        "regime targeting": target_weights(sig[f"regime_var_{k}"].to_numpy(), sigma_star, d.CAP),
        "GARCH-t targeting": target_weights(sig["garch_t"].to_numpy(), sigma_star, d.CAP),
        "EWMA targeting": target_weights(sig["ewma"].to_numpy(), sigma_star, d.CAP),
        "binary regime": (sig[f"p_turbulent_{k}"].to_numpy() < 0.5).astype(np.float64),
        "binary threshold": 1.0 - sig["threshold_turbulent"].to_numpy(),
    }


def next_dates(closes: pd.DatetimeIndex) -> pd.Series:
    """For each close, the date of the next trading day, whose return the weight earns. The
    last close has no next day in the data, so it gets the following calendar day."""
    nxt = closes[1:].append(pd.DatetimeIndex([closes[-1] + pd.Timedelta(days=1)]))
    return pd.Series(nxt, index=closes)


def in_period(earned_on: pd.Series, period: Period) -> np.ndarray:
    """True where the return is dated in the period: before the holdout start for the full
    history, on or after it for the holdout (section 7)."""
    inside = (earned_on >= d.HOLDOUT_START).to_numpy()
    return np.asarray(inside if period == "holdout" else ~inside)


def rule_returns(
    settings: Settings, label: str, r: pd.Series, sig: pd.DataFrame, period: Period
) -> tuple[Runs, pd.DatetimeIndex, float]:
    """Net daily returns of every rule, state count and cost multiple on the period's days."""
    td = p11.targeting_data(settings, label)
    idx = sig.dropna().index.intersection(td.next_excess.dropna().index)
    idx = idx.intersection(td.cost.dropna().index)
    sig, nxt, cost = sig.loc[idx], td.next_excess.loc[idx], td.cost.loc[idx]
    earned_on = next_dates(pd.DatetimeIndex(td.next_excess.index)).loc[idx]
    keep = p11.scoring_mask(label, pd.DatetimeIndex(idx), horizon=1) & in_period(earned_on, period)
    sigma_star = float(np.std(r.iloc[: d.MIN_TRAIN].to_numpy(), ddof=1) * math.sqrt(252))
    runs: Runs = {}
    for k in d.STATES:
        for rule, w in weights(sig, sigma_star, k).items():
            if k != d.HEADLINE_STATES and rule not in REGIME_RULES:
                continue  # baselines do not depend on the state count
            for mult in d.COST_MULTIPLIERS:
                run = run_targeting(w, nxt.to_numpy(), cost.to_numpy() * mult)
                runs[(k, rule, mult)] = run.returns[keep]
                runs[(k, rule + " weights", mult)] = run.weights[keep]
                runs[(k, rule + " turnover", mult)] = run.turnover[keep]
    return runs, pd.DatetimeIndex(idx[keep]), sigma_star


def _get(runs: Runs, k: int, rule: str,
         mult: float = 1.0) -> np.ndarray:  # fmt: skip
    # "binary regime weights" and "binary regime turnover" belong to their rule's state count
    base = rule.removesuffix(" weights").removesuffix(" turnover")
    kk = k if base in REGIME_RULES else d.HEADLINE_STATES
    return runs[(kk, rule, mult)]


def is_flat(x: np.ndarray) -> bool:
    """True when returns are constant, so the Sharpe ratio is undefined. This happens when a
    binary rule is out of the market for a whole window (deviation of 2026-12-26)."""
    return x.size < 2 or bool(np.std(x, ddof=1) == 0.0)


def safe_metrics(ret: np.ndarray) -> dict[str, object]:
    """The section 5 measures, with NaN (and a note saying why) for any measure the series
    cannot have, instead of stopping the whole run."""
    nan = float("nan")
    if is_flat(ret):
        return {"sharpe": nan, "ann_vol": 0.0, "vol_of_vol": nan, "skew": nan,
                "max_dd_matched": nan, "worst_1pct_matched": nan,
                "note": "returns have no variance"}  # fmt: skip
    try:
        return {**metrics(ret), "note": ""}
    except InvalidParameterError as err:
        # for example a rule invested on very few days, scaled to 10% volatility, can show a
        # day below -100%, which has no drawdown
        base = {"sharpe": sharpe(ret), "ann_vol": float(np.std(ret, ddof=1) * math.sqrt(252)),
                "vol_of_vol": nan, "skew": float(stats.skew(ret)),
                "max_dd_matched": nan, "worst_1pct_matched": nan}  # fmt: skip
        return {**base, "note": str(err)}


def metric_rows(label: str, runs: Runs) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for k in d.STATES:
        for rule in RULES:
            if k != d.HEADLINE_STATES and rule not in REGIME_RULES:
                continue
            for mult in d.COST_MULTIPLIERS:
                ret = _get(runs, k, rule, mult)
                w = _get(runs, k, rule + " weights", mult)
                m = safe_metrics(ret)
                m.update({"flat": is_flat(ret),
                          "turnover": float(_get(runs, k, rule + " turnover", mult).mean()),
                          "avg_leverage": float(w.mean()),
                          "at_cap": float(np.mean(np.isclose(w, d.CAP))),
                          "invested": float(np.mean(w > 0))})  # fmt: skip
                rows.append({"series": label, "states": k, "rule": rule, "cost_mult": mult, **m})
    return rows


def compare(ra: np.ndarray, rb: np.ndarray, a: str, b: str) -> dict[str, object]:
    """Paired bootstrap of the Sharpe difference, or "not computable" with the reason when a
    rule's returns are constant (owner's decision, 2026-12-26: p counts as 1 in Holm)."""
    nan = float("nan")
    flat = [name for name, x in ((a, ra), (b, rb)) if is_flat(x)]
    reason = ""
    if flat:
        reason = " and ".join(flat) + " returns have no variance"
    else:
        try:
            res = sharpe_difference(ra, rb, d.BOOT_BLOCK, d.BOOT_REPS, d.SEED)
        except InvalidParameterError:
            # a rule invested on very few days can give a resample with no variance
            reason = "a bootstrap resample had no variance"
    if reason:
        return {"computable": False, "reason": reason, "diff": nan, "p_value": nan,
                "ci_low": nan, "ci_high": nan}  # fmt: skip
    return {"computable": True, "reason": "", "diff": res.diff, "p_value": res.p_value,
            "ci_low": res.ci_low, "ci_high": res.ci_high}  # fmt: skip


def test_rows(label: str, runs: Runs,
              days: pd.DatetimeIndex) -> list[dict[str, object]]:  # fmt: skip
    """The registered comparisons at 1x costs, on the whole period and split at 2008, and
    H1 and H2 again at the other cost multiples (section 6)."""
    rows: list[dict[str, object]] = []
    early = np.asarray(days < d.SPLIT)
    every = np.ones(days.size, dtype=bool)
    for tid, a, b, k, conf in TESTS:
        jobs = [("all", every, 1.0)]
        if tid in ("H1", "H2"):
            jobs += [("before 2008", early, 1.0), ("2008 on", ~early, 1.0)]
            jobs += [(f"costs {m:g}x", every, m) for m in d.COST_MULTIPLIERS if m != 1.0]
        for part, m, mult in jobs:
            if m.sum() < 10 * d.BOOT_BLOCK:
                continue  # too few days to bootstrap (for example no days before 2008)
            ra, rb = _get(runs, k, a, mult)[m], _get(runs, k, b, mult)[m]
            rows.append({"series": label, "test": tid, "part": part, "rule": a, "against": b,
                         "states": k, "cost_mult": mult,
                         "confirmatory": conf and part == "all",
                         **compare(ra, rb, a, b), "n_days": int(m.sum())})  # fmt: skip
    return rows


def describe(label: str, r: pd.Series) -> dict[str, pd.DataFrame]:
    """Change points and smoothed probabilities (section 6): description only, never traded."""
    x = r.to_numpy()
    breaks = pelt(x)
    v0 = float(np.var(x[: d.BOCPD_PRIOR_DAYS], ddof=1))
    alarms = bocpd(x, BocpdConfig(var0=v0)).alarms
    cp = pd.DataFrame(
        [{"series": label, "method": "PELT", "date": r.index[i]} for i in breaks]
        + [{"series": label, "method": "BOCPD alarm", "date": r.index[i]} for i in alarms]
    )  # fmt: skip
    try:
        fit = fit_markov_switching(x, EMConfig(k=d.HEADLINE_STATES, seed=d.SEED))
    except RegimeEstimationError as err:
        # charts only (section 6), so a failed fit is recorded, not allowed to stop the run
        note = pd.DataFrame([{"series": label, "note": f"full-sample fit failed: {err}"}])
        empty = pd.DataFrame(columns=["series", "month", "p_turbulent"])
        return {"change_points": cp, "smoothed_monthly": empty, "full_sample_fit": note}
    sm = kim_smoother(hamilton_filter(x, fit.params), fit.params).smoothed[:, -1]
    monthly = pd.Series(sm, index=r.index).resample("ME").mean()
    smooth = pd.DataFrame(
        {"series": label, "month": monthly.index, "p_turbulent": monthly.to_numpy()}
    )
    p = fit.params
    row = {"series": label, "sigma_calm": p.sigmas[0], "sigma_turbulent": p.sigmas[1],
           "stay_calm": p.transition[0, 0], "stay_turbulent": p.transition[1, 1],
           "loglik": fit.loglik, "bic": fit.bic, "note": ""}  # fmt: skip
    full = pd.DataFrame([row])
    return {"change_points": cp, "smoothed_monthly": smooth, "full_sample_fit": full}


def forecast_table(label: str, rt: RealTimeRegimes, commit: str) -> pd.DataFrame:
    """Dated next-day probabilities of the headline model (section 7)."""
    refit_dates = pd.Series(rt.refits.index, index=rt.refits.index)
    out = rt.next_day.round(6).copy()
    out.columns = [f"p_state{j}" for j in out.columns]
    out.insert(0, "refit_date", refit_dates.reindex(out.index, method="ffill").dt.date)
    out.index = pd.DatetimeIndex(out.index).date
    out.index.name = "origin"
    out["commit"] = commit[:7]
    return out


def series_job(job: tuple[str, Period, str]) -> dict[str, pd.DataFrame]:
    """Everything for one series. Loads settings itself so it can run in a worker process."""
    label, period, commit = job
    settings = load_settings()
    r = d.returns(settings, label, end=d.HOLDOUT_START if period == "full" else None)
    sig, rts, garch_failed = signals(r)
    runs, days, sigma_star = rule_returns(settings, label, r, sig, period)
    out: dict[str, pd.DataFrame] = {
        "metrics": pd.DataFrame(metric_rows(label, runs)),
        "tests": pd.DataFrame(test_rows(label, runs, days)),
    }
    refits = [{"series": label, "model": f"{k}-state", "refits": len(rt.refits),
               "failed": rt.failed_refits,
               "warm_at_cap": int((rt.refits["n_iter"] >= RefitSpec().warm_iter).sum())}
              for k, rt in rts.items()]  # fmt: skip
    refits.append({"series": label, "model": "GARCH-t", "refits": len(rts[2].refits),
                   "failed": garch_failed, "warm_at_cap": 0})  # fmt: skip
    out["refits"] = pd.DataFrame(refits)
    out["sample"] = pd.DataFrame([{"series": label, "returns_from": r.index[0],
                                   "returns_to": r.index[-1], "first_day": days[0],
                                   "last_day": days[-1], "n_days": len(days),
                                   "sigma_star": sigma_star}])  # fmt: skip
    if period == "full":
        out.update(describe(label, r))
        out[f"forecasts_{label}"] = forecast_table(label, rts[d.HEADLINE_STATES], commit)
    return out
