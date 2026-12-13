"""Pillar 11 real-data study: the work done for one series (run in parallel, one process each).

Forecasts are the slow part (about 700 refits of six GARCH models per series), so they are
cached as parquet in the data folder and reused when the cache's data-through date matches.
Everything after that (losses, tests, vol targeting) is recomputed on every run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import stats

from quant_research.data.settings import Settings, load_settings
from quant_research.studies import pillar11_real_data as d
from quant_research.vol import (
    Ewma,
    RollingSpec,
    VolatilityModel,
    core_models,
    rolling_forecasts,
)
from quant_research.vol.evaluate import (
    diebold_mariano,
    loss,
    mincer_zarnowitz,
    model_confidence_set,
    realised_target,
)
from quant_research.vol.targeting import (
    bootstrap_difference,
    metrics,
    run_targeting,
    sharpe_difference,
    target_weights,
    vol_of_vol,
    worst_1pct_matched,
)

log = logging.getLogger(__name__)

BENCH = "GARCH-N"  # H1 and H2 benchmark
TARGET_MODEL = "GARCH-t"  # fixed in advance for H4 and H5
# name -> (estimation window, accept boundary fits); the third is the sensitivity run of the
# 2026-12-13 deviation, never confirmatory
WINDOWS: dict[str, tuple[int | None, bool]] = {
    "expanding": (None, False),
    "rolling10y": (d.ROLLING_WINDOW, False),
    "expanding_boundary": (None, True),
}
HARVEY_LAMBDA = 0.5 ** (1 / 20)  # EWMA with a 20-day half-life
DECADE_SPLIT = pd.Timestamp("2008-01-01")


def cache_dir(settings: Settings) -> Path:
    return settings.data_dir / "studies" / "pillar11" / "forecasts"


def _forecast_all(
    r: pd.Series, window: int | None, accept_boundary: bool = False
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Forecasts of all nine models; the dict holds failed refits per model and, under
    ``"__refits__"``, the number of refits each model had."""
    spec = RollingSpec(d.HORIZONS, d.MIN_TRAIN, d.REFIT_EVERY, window)
    frames, failed = {}, {}
    for model in core_models(d.HORIZONS, accept_boundary):
        out = rolling_forecasts(model, r, spec)
        frames[model.name] = out.variance
        failed[model.name] = out.failed_refits
        failed["__refits__"] = len(out.refits)
    return pd.concat(frames, axis=1), failed


def forecasts(
    settings: Settings, label: str, r: pd.Series, window: str, through: str
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cached rolling forecasts for one series and window; columns (model, horizon)."""
    folder = cache_dir(settings)
    folder.mkdir(parents=True, exist_ok=True)
    path, meta = folder / f"{label}_{window}.parquet", folder / f"{label}_{window}.json"
    if path.exists() and meta.exists():
        info = json.loads(meta.read_text())
        if info.get("data_through") == through:
            f = pd.read_parquet(path)
            pairs = cast(list[tuple[str, str]], f.columns.tolist())
            f.columns = pd.MultiIndex.from_tuples([(m, int(h)) for m, h in pairs])
            return f, {k: int(v) for k, v in info["failed"].items()}
    f, failed = _forecast_all(r, *WINDOWS[window])
    out = f.copy()
    # parquet wants string column labels; horizons are turned back into ints on reading
    labels = cast(list[tuple[str, int]], f.columns.tolist())
    out.columns = pd.MultiIndex.from_tuples([(m, str(h)) for m, h in labels])
    out.to_parquet(path)
    meta.write_text(json.dumps({"data_through": through, "failed": failed}))
    return f, failed


def _common(label: str, f: pd.DataFrame, targets: pd.DataFrame) -> pd.DatetimeIndex:
    """Origins where every model and horizon has a forecast and the 22-day target exists."""
    ok = f.notna().all(axis=1) & targets.notna().all(axis=1)
    idx = f.index[ok.to_numpy(dtype=bool)]
    keep = d.scoring_mask(label, pd.DatetimeIndex(f.index))
    keep_s = pd.Series(keep, index=f.index)
    return pd.DatetimeIndex(idx[keep_s.loc[idx].to_numpy(dtype=bool)])


def _losses(f: pd.DataFrame, y: pd.DataFrame, name: str, h: int) -> pd.DataFrame:
    models = list(dict.fromkeys(f.columns.get_level_values(0)))
    return pd.DataFrame({m: loss(name, f[(m, h)].to_numpy(), y[h].to_numpy()) for m in models},
                        index=f.index)  # fmt: skip


def _dm_rows(label: str, lf: pd.DataFrame, against: str, tag: str, h: int) -> list[dict[str, Any]]:
    rows = []
    for m in lf.columns:
        if m == against:
            continue
        res = diebold_mariano(lf[m].to_numpy(), lf[against].to_numpy(), horizon=h)
        rows.append(
            {"series": label, "test": tag, "model": m, "against": against,
             "mean_diff": res.mean_diff, "stat": res.stat, "p_value": res.p_value}
        )  # fmt: skip
    return rows


def evaluate(label: str, f: pd.DataFrame, r: pd.Series) -> dict[str, pd.DataFrame]:
    """Losses and tests on the common evaluation sample of one series (expanding window)."""
    targets = pd.concat({h: realised_target(r, h) for h in d.HORIZONS}, axis=1).loc[f.index]
    idx = _common(label, f, targets)
    f, y = f.loc[idx], targets.loc[idx]
    mean_rows, dm_rows, mcs_rows, mz_rows = [], [], [], []
    for name in ("QLIKE", "MSE"):
        for h in d.HORIZONS:
            lf = _losses(f, y, name, h)
            mean_rows += [{"series": label, "loss": name, "horizon": h, "model": m,
                           "mean_loss": float(v)} for m, v in lf.mean().items()]  # fmt: skip
            if h == 1:
                mcs = model_confidence_set(lf, d.MCS_SIZE, 1, d.MCS_REPS, d.SEED)
                mcs_rows += [
                    {"series": label, "loss": name, "model": m, "mcs_p": float(p),
                     "included": m in mcs.included}
                    for m, p in mcs.pvalues.items()
                ]  # fmt: skip
                dm_rows += _dm_rows(label, lf, BENCH, f"H2-{name}", 1)
                pair = lf[["GJR-t", "GARCH-t"]]
                dm_rows += _dm_rows(label, pair, "GARCH-t", f"H3-{name}", 1)
            if h == 22:  # exploratory: non-overlapping 22-day blocks
                dm_rows += _dm_rows(label, lf.iloc[::22], BENCH, f"X22-{name}", 1)
    for m in dict.fromkeys(f.columns.get_level_values(0)):
        for h in d.HORIZONS:
            z = mincer_zarnowitz(f[(m, h)].to_numpy(), y[h].to_numpy(), horizon=h)
            mz_rows.append({"series": label, "model": m, "horizon": h, "intercept": z.intercept,
                            "slope": z.slope, "p_value": z.p_value, "r2": z.r2})  # fmt: skip
    q1 = _losses(f, y, "QLIKE", 1)
    era = np.where(idx < DECADE_SPLIT, "before 2008", "2008 on")
    decade = (idx.year // 10 * 10).astype(str) + "s"
    sub = []
    for key, groups in (("era", era), ("decade", decade)):
        for g, part in q1.groupby(groups):
            if len(part) < 250:
                continue  # a sliver of a decade says nothing
            sub += [{"series": label, "split": key, "group": g, "model": m, "mean_qlike": float(v),
                     "n": len(part)} for m, v in part.mean().items()]  # fmt: skip
    info = pd.DataFrame([{"series": label, "first_origin": idx[0], "last_origin": idx[-1],
                          "n_origins": len(idx)}])  # fmt: skip
    return {"mean_loss": pd.DataFrame(mean_rows), "dm": pd.DataFrame(dm_rows),
            "mcs": pd.DataFrame(mcs_rows), "mz": pd.DataFrame(mz_rows),
            "subperiod": pd.DataFrame(sub), "sample": info}  # fmt: skip


def rolling_window_losses(label: str, f: pd.DataFrame, r: pd.Series) -> pd.DataFrame:
    """Exploratory: mean 1-day QLIKE with ten-year rolling estimation windows."""
    targets = pd.concat({h: realised_target(r, h) for h in d.HORIZONS}, axis=1).loc[f.index]
    idx = _common(label, f, targets)
    lf = _losses(f.loc[idx], targets.loc[idx], "QLIKE", 1)
    return pd.DataFrame([{"series": label, "model": m, "mean_qlike": float(v)}
                         for m, v in lf.mean().items()])  # fmt: skip


def _harvey(r: pd.Series) -> pd.Series:
    model: VolatilityModel = Ewma(lam=HARVEY_LAMBDA)
    x = r.to_numpy()
    v = model.fit(x[: d.MIN_TRAIN]).forecast(x, d.MIN_TRAIN - 1, (1,))[:, 0]
    return pd.Series(v, index=r.index[d.MIN_TRAIN - 1 :])


def targeting(
    settings: Settings, label: str, f: pd.DataFrame, r: pd.Series
) -> dict[str, pd.DataFrame]:
    """Daily vol targeting with each model's 1-day forecast, against buy and hold."""
    td = d.targeting_data(settings, label)
    v1 = f.xs(1, axis=1, level=1).copy()
    v1["EWMA-20d (Harvey)"] = _harvey(r)
    idx = v1.dropna().index.intersection(td.next_excess.index)
    v1, nxt, cost = v1.loc[idx], td.next_excess.loc[idx], td.cost.loc[idx]
    # returns earned on a day inside the constructed 30Y window are dropped (deviation)
    keep = d.scoring_mask(label, pd.DatetimeIndex(idx), horizon=1)
    sigma_star = float(np.std(r.iloc[: d.MIN_TRAIN].to_numpy(), ddof=1) * np.sqrt(252))
    runs: dict[tuple[str, float], np.ndarray] = {}
    rows = []
    for mult in d.COST_MULTIPLIERS:
        c = cost.to_numpy() * mult
        bench = run_targeting(np.ones(len(idx)), nxt.to_numpy(), c)
        runs[("buy and hold", mult)] = bench.returns[keep]
        rows.append({"series": label, "strategy": "buy and hold", "cost_mult": mult,
                     **metrics(bench.returns[keep])})  # fmt: skip
        for m in v1.columns:
            w = target_weights(v1[m].to_numpy(), sigma_star, d.CAP)
            run = run_targeting(w, nxt.to_numpy(), c)
            runs[(m, mult)] = run.returns[keep]
            rows.append({"series": label, "strategy": m, "cost_mult": mult,
                         **metrics(run.returns[keep], run, d.CAP)})  # fmt: skip
    a, b = runs[(TARGET_MODEL, 1.0)], runs[("buy and hold", 1.0)]
    tests = []
    for name, fn in (("H4 sharpe", None), ("H5 vol of vol", vol_of_vol),
                     ("H5 worst 1% (matched)", worst_1pct_matched)):  # fmt: skip
        res = (sharpe_difference(a, b, d.BOOT_BLOCK, d.BOOT_REPS, d.SEED) if fn is None
               else bootstrap_difference(fn, a, b, d.BOOT_BLOCK, d.BOOT_REPS, d.SEED))  # fmt: skip
        tests.append({"series": label, "test": name, "diff": res.diff, "p_value": res.p_value,
                      "ci_low": res.ci_low, "ci_high": res.ci_high})  # fmt: skip
    hv = sharpe_difference(runs[("EWMA-20d (Harvey)", 1.0)], b, d.BOOT_BLOCK, d.BOOT_REPS, d.SEED)
    tests.append({"series": label, "test": "X Harvey sharpe", "diff": hv.diff,
                  "p_value": hv.p_value, "ci_low": hv.ci_low, "ci_high": hv.ci_high})  # fmt: skip
    info = pd.DataFrame([{"series": label, "first_day": idx[0], "last_day": idx[-1],
                          "n_days": int(keep.sum()), "sigma_star": sigma_star}])  # fmt: skip
    return {"vt_metrics": pd.DataFrame(rows), "vt_tests": pd.DataFrame(tests), "vt_sample": info}


def rank_link(mean_loss: pd.DataFrame, vt: pd.DataFrame, label: str) -> pd.DataFrame:
    """Exploratory: across the nine models, does lower 1-day QLIKE go with higher net Sharpe?"""
    rows = mean_loss[(mean_loss["loss"] == "QLIKE") & (mean_loss["horizon"] == 1)]
    q = rows.set_index("model")["mean_loss"]
    s = vt[(vt["cost_mult"] == 1.0)].set_index("strategy")["sharpe"].reindex(q.index)
    neg_q = -np.asarray(q.to_numpy(dtype=float))
    rho = float(stats.spearmanr(neg_q, np.asarray(s.to_numpy(dtype=float))).statistic)
    return pd.DataFrame([{"series": label, "spearman_low_qlike_high_sharpe": rho}])


def series_job(label: str) -> dict[str, pd.DataFrame]:
    """Everything for one series. Loads settings itself so it can run in a worker process."""
    settings = load_settings()
    r = d.forecast_returns(settings, label)
    through = f"{r.index[-1]:%Y-%m-%d}:{len(r)}"  # cache key: this series' own last day
    out: dict[str, pd.DataFrame] = {}
    fexp, failed = forecasts(settings, label, r, "expanding", through)
    froll, failed_roll = forecasts(settings, label, r, "rolling10y", through)
    out.update(evaluate(label, fexp, r))
    out["rolling10y"] = rolling_window_losses(label, froll, r)
    out.update(targeting(settings, label, fexp, r))
    out["rank_link"] = rank_link(out["mean_loss"], out["vt_metrics"], label)
    fsens, failed_sens = forecasts(settings, label, r, "expanding_boundary", through)
    sens = evaluate(label, fsens, r)
    sens.update(targeting(settings, label, fsens, r))
    for key in ("mcs", "dm", "mean_loss", "vt_tests", "vt_metrics"):
        out[f"sens_{key}"] = sens[key]
    out["failed_refits"] = pd.DataFrame(
        [{"series": label, "window": w, "model": m, "failed": n, "refits": fl["__refits__"]}
         for w, fl in (("expanding", failed), ("rolling10y", failed_roll),
                       ("expanding_boundary", failed_sens))
         for m, n in fl.items() if m != "__refits__"]
    )  # fmt: skip
    return out
