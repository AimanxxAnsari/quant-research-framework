"""The pre-registered tests H1 to H6 for Pillar 6 (PREREGISTRATION.md section 7).

Families: ``curve`` (24 trials), ``fx-short`` (42), ``fx-screen`` (7). Each family's daily
matrix has one column per trial on the union of the family's trading days; a day outside a
trial's own half-years is cash, an excess return of zero. A trial's own Sharpe ratio uses only
its own trading days.

A trial that never holds a position has zero variance and cannot beat cash. The SPA/StepM
bootstrap, the effective number of trials and the deflated Sharpe ratio divide by that
variance, so such trials are left out of those three calculations and counted in the output.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant_research.pairs.sharpe_diff import sharpe_difference
from quant_research.studies.pillar6_real_data import COST_MULTIPLIERS, SEED
from quant_research.validation.multiple_testing import (
    bhy,
    data_snooping,
    holm,
    sharpe_from_pvalue,
    sharpe_pvalue,
)
from quant_research.validation.pbo import cscv
from quant_research.validation.sharpe import (
    deflated_sharpe,
    effective_number_of_trials,
    sharpe_stats,
)

ALPHA = 0.05
REPS = 1000
PBO_BLOCKS = 16
LW_BLOCK = 10
DSR_PASS = 0.95
TRADING_DAYS = 252
FAMILIES = ("curve", "fx-short", "fx-screen")


def annual_sharpe(r: pd.Series | np.ndarray) -> float:
    a = np.asarray(r, dtype=float)
    a = a[np.isfinite(a)]
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return float(a.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def split_id(tid: str) -> dict[str, str]:
    family, asset, rule, variant = tid.split("|")
    return {"family": family, "asset": asset, "rule": rule, "variant": variant}


def family_matrix(returns: pd.DataFrame, family: str, variant: str = "plain") -> pd.DataFrame:
    """The family's trials on the union of their own trading days (section 9, item 4); a day
    outside one trial's half-years is cash. Days on which no trial of the family trades are
    dropped, even if another family trades then."""
    cols = [c for c in returns.columns if c.startswith(f"{family}|") and c.endswith(f"|{variant}")]
    m = returns[cols].sort_index()
    return m.loc[m.notna().any(axis=1)].fillna(0.0)


def trial_table(by_cost: dict[float, pd.DataFrame],
                activity: dict[str, dict[str, float]]) -> pd.DataFrame:  # fmt: skip
    """One row per trial (and twin): where, when, Sharpe at every cost level, activity."""
    one = by_cost[1.0]
    rows = []
    for tid in one.columns:
        s = one[tid].dropna()
        a = activity.get(tid, {})
        trips = a.get("round trips", 0.0)
        row: dict[str, Any] = {"trial": tid, **split_id(tid), "start": s.index[0].date(),
                               "end": s.index[-1].date(), "days": len(s)}  # fmt: skip
        row.update({f"sharpe x{m:g}": annual_sharpe(by_cost[m][tid]) for m in COST_MULTIPLIERS})
        row.update({
            "round trips": trips,
            "avg holding days": a.get("days in position", 0.0) / trips if trips else 0.0,
            "share in position": a.get("days in position", 0.0) / max(len(s), 1),
            "hit rate": a.get("winning trips", 0.0) / trips if trips else float("nan"),
            "worst trip": a.get("worst trip", 0.0),
            "stops": a.get("stops", 0.0),
        })  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows).set_index("trial").sort_index()


def _live(m: pd.DataFrame) -> pd.DataFrame:
    return m.loc[:, m.std(ddof=1) > 0]


def h1_h2(returns: pd.DataFrame, table: pd.DataFrame) -> dict[str, Any]:
    """SPA per family, Holm across families; StepM survivors; BHY haircut per family."""
    out: dict[str, Any] = {}
    for fam in FAMILIES:
        m = family_matrix(returns, fam)
        live = _live(m)
        res = data_snooping(live.to_numpy(), size=ALPHA, reps=REPS, seed=SEED)
        plain = table[(table["family"] == fam) & (table["variant"] == "plain")]
        years = plain["days"].to_numpy() / TRADING_DAYS
        sr = plain["sharpe x1"].to_numpy()
        p = np.array([sharpe_pvalue(s, y) for s, y in zip(sr, years, strict=True)])
        adj = bhy(p)
        table.loc[plain.index, "p single"] = p
        table.loc[plain.index, "p BHY"] = adj
        cut = [sharpe_from_pvalue(a, y, s) for a, y, s in zip(adj, years, sr, strict=True)]
        table.loc[plain.index, "haircut sharpe"] = cut
        out[fam] = {
            "start": str(m.index[0].date()), "end": str(m.index[-1].date()),
            "trials": m.shape[1], "never traded": int(m.shape[1] - live.shape[1]),
            "spa_p": res.spa_pvalue, "reality_check_p": res.spa_pvalue_upper,
            "stepm_survivors": [str(live.columns[i]) for i in res.better],
            "bhy_survivors": plain.index[(adj < ALPHA) & (sr > 0)].tolist(),
        }  # fmt: skip
    spa = holm(np.array([out[f]["spa_p"] for f in FAMILIES]))
    for f, a in zip(FAMILIES, spa, strict=True):
        out[f]["spa_p_holm"] = float(a)
        out[f]["reject_no_skill"] = bool(a < ALPHA)
    return out


def h3(returns: pd.DataFrame, table: pd.DataFrame) -> dict[str, Any]:
    """Deflated Sharpe ratio of each family's best trial (own trading days)."""
    out: dict[str, Any] = {}
    for fam in FAMILIES:
        live = _live(family_matrix(returns, fam))
        if live.shape[1] == 0:
            out[fam] = {"best": None, "dsr": None, "passes": False}
            continue
        plain = table.loc[live.columns]
        best = str(plain["sharpe x1"].idxmax())
        own = returns[best].dropna().to_numpy()
        st = sharpe_stats(own)
        per_period = [sharpe_stats(returns[c].dropna().to_numpy()).sharpe for c in live.columns]
        n_eff = effective_number_of_trials(live.to_numpy())
        d = deflated_sharpe(st.sharpe, st.n_obs, st.skew, st.kurtosis,
                            float(np.var(per_period, ddof=1)) if len(per_period) > 1 else 0.0,
                            max(n_eff, 1.0))  # fmt: skip
        out[fam] = {"best": best, "best_sharpe": annual_sharpe(own), "n_effective": n_eff,
                    "dsr": d.dsr, "threshold_annual": d.threshold * np.sqrt(TRADING_DAYS),
                    "passes": bool(d.dsr >= DSR_PASS)}  # fmt: skip
    return out


def h4(returns: pd.DataFrame) -> dict[str, Any]:
    """Probability of backtest overfitting by CSCV with 16 blocks, per family."""
    out: dict[str, Any] = {}
    for fam in FAMILIES:
        m = family_matrix(returns, fam)
        r = cscv(m.to_numpy(), PBO_BLOCKS)
        out[fam] = {"pbo": r.pbo, "degradation_slope": r.degradation_slope,
                    "prob_oos_loss": r.prob_oos_loss}  # fmt: skip
    return out


def h5(table: pd.DataFrame) -> pd.DataFrame:
    """Share of trials with a positive Sharpe ratio at each cost multiple, per family/variant."""
    cols = [f"sharpe x{m:g}" for m in COST_MULTIPLIERS]
    positive = (table[cols] > 0).astype(float)
    return positive.groupby([table["family"], table["variant"]]).mean()


def _max_drawdown(r: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + r)
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def h6(returns: pd.DataFrame, table: pd.DataFrame) -> dict[str, Any]:
    """Stop-loss twins against the registered rules: Ledoit-Wolf on family averages, Holm
    across families, and per-trial Sharpe differences."""
    out: dict[str, Any] = {}
    for fam in FAMILIES:
        plain = family_matrix(returns, fam, "plain")
        stop = family_matrix(returns, fam, "stop")
        stop = stop.reindex(index=plain.index).fillna(0.0)
        a, b = stop.mean(axis=1).to_numpy(), plain.mean(axis=1).to_numpy()
        lw = sharpe_difference(a, b, block=LW_BLOCK, reps=REPS, seed=SEED)
        out[fam] = {
            "sharpe_stop": lw.sharpe_a * np.sqrt(TRADING_DAYS),
            "sharpe_plain": lw.sharpe_b * np.sqrt(TRADING_DAYS),
            "difference": lw.difference * np.sqrt(TRADING_DAYS),
            "p": lw.p_value,
            "max_drawdown_stop": _max_drawdown(a), "max_drawdown_plain": _max_drawdown(b),
        }  # fmt: skip
    adj = holm(np.array([out[f]["p"] for f in FAMILIES]))
    for f, p in zip(FAMILIES, adj, strict=True):
        out[f]["p_holm"] = float(p)
        out[f]["stop_changes_sharpe"] = bool(p < ALPHA)

    def by_base(variant: str) -> pd.Series:
        rows = table[table["variant"] == variant]["sharpe x1"]
        rows.index = [str(t).rsplit("|", 1)[0] for t in rows.index]
        return rows

    diff = (by_base("stop") - by_base("plain")).dropna()
    out["per_trial"] = {"median_difference": float(diff.median()),
                        "share_improved": float((diff > 0).mean()),
                        "trials": int(len(diff))}  # fmt: skip
    return out


def lo_interval(r: pd.Series | np.ndarray, z: float = 1.959964) -> dict[str, float]:
    """Annualised Sharpe ratio with a 95% interval from Lo (2002), iid case:
    se(SR) = sqrt((1 + SR^2 / 2) / T) with SR per period."""
    a = np.asarray(r, dtype=float)
    a = a[np.isfinite(a)]
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    sr = float(a.mean() / sd) if sd > 0 else 0.0
    se = float(np.sqrt((1.0 + sr * sr / 2.0) / max(len(a), 1)))
    k = float(np.sqrt(TRADING_DAYS))
    return {"sharpe": sr * k, "low": (sr - z * se) * k, "high": (sr + z * se) * k,
            "days": float(len(a))}  # fmt: skip
