"""Pillar 10, step 10.6: the allocation strategies and the registered tests.

``AllocationPortfolio`` turns one ``portfolio.allocators`` method into a Pillar 7 style
decision strategy: at each month end it estimates weights from the last 60 monthly excess
returns of the eligible assets and holds them to the next decision. If the method fails
(the covariance fails the Cholesky check, or an optimiser error) it keeps the previous
weights on the assets still eligible, renormalised to sum to one, and the failure is counted
(pre-registration section 5). With no previous weights it holds cash that month.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from quant_research.backtest import weights_engine
from quant_research.backtest.config import BacktestConfig
from quant_research.backtest.market import Market
from quant_research.pairs.sharpe_diff import sharpe_difference
from quant_research.portfolio.allocators import Allocator, estimate_cov
from quant_research.portfolio.errors import OptimisationError, SingularCovarianceError
from quant_research.portfolio.risk import risk_shares
from quant_research.studies import pillar10_real_data as d
from quant_research.trend.calendar import hold
from quant_research.trend.evaluate import describe, period_excess_returns
from quant_research.validation.multiple_testing import holm
from quant_research.validation.pbo import cscv
from quant_research.validation.sharpe import (
    deflated_sharpe,
    effective_number_of_trials,
    sharpe_stats,
)

log = logging.getLogger(__name__)
BENCHMARK = "1/N"
MONTHS = 12
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 3.0)
HELD = 1e-6  # a weight above this counts as a holding


@dataclass
class AllocationPortfolio:
    """One allocation method on the 16-asset market (or a subset of it).

    ``decisions`` is the whole registered calendar; ``window`` is the number of monthly
    returns behind each decision (None: expanding, exploratory)."""

    method: Allocator
    decisions: pd.DatetimeIndex
    window: int | None = d.WINDOW
    assets: tuple[str, ...] = d.ASSETS
    min_assets: int = d.MIN_ASSETS
    failures: list[str] = field(default_factory=list)
    _cache: dict[tuple[pd.Timestamp, int], pd.DataFrame] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.method.name

    def _inside(self, market: Market) -> pd.DatetimeIndex:
        keep = (self.decisions >= market.dates[0]) & (self.decisions <= market.dates[-1])
        return pd.DatetimeIndex(self.decisions[keep])

    def _window(self, rets: pd.DataFrame, i: int, live: list[str]) -> np.ndarray:
        lo = 0 if self.window is None else i - self.window + 1
        win = rets.iloc[lo : i + 1][live]
        return win.dropna().to_numpy() if self.window is None else win.to_numpy()

    def _compute(self, market: Market) -> pd.DataFrame:
        dec = self._inside(market)
        rets = d.monthly_excess(market, dec)[list(self.assets)]
        ok = d.eligibility(market, self.decisions, rets, self.window)
        out = pd.DataFrame(0.0, index=dec, columns=market.assets)
        prev: pd.Series | None = None
        fails: list[str] = []
        for i, t in enumerate(dec):
            live = [a for a in self.assets if ok.at[t, a]]
            if len(live) < self.min_assets:
                prev = None
                continue
            try:
                w = pd.Series(self.method.weights(self._window(rets, i, live)), index=live)
            except (OptimisationError, SingularCovarianceError) as exc:
                fails.append(f"{t:%Y-%m-%d}: {exc}")
                kept = prev.reindex(live).fillna(0.0) if prev is not None else None
                if kept is None or kept.sum() <= 0:
                    prev = None
                    continue
                w = kept / kept.sum()
            out.loc[t, live] = w.to_numpy()
            prev = w
        self.failures = fails
        return out

    def decision_weights(self, market: Market) -> pd.DataFrame:
        """Weights at each decision inside ``market`` (zero rows: cash). Cached per market end,
        so cost sweeps reuse the answer; the look-ahead check still recomputes each cut."""
        key = (market.dates[-1], len(market.dates))
        if key not in self._cache:
            self._cache[key] = self._compute(market)
        return self._cache[key]

    def target_weights(self, market: Market) -> pd.DataFrame:
        return hold(self.decision_weights(market), market.dates)


@dataclass(frozen=True)
class MethodRun:
    """One method at one cost level: monthly net excess returns (held months only, indexed
    by the decision that starts the month) and traded notional per year as a multiple of
    NAV, drift trades included."""

    monthly: pd.Series
    turnover: float


def run_one(market: Market, strat: AllocationPortfolio, config: BacktestConfig) -> MethodRun:
    result = weights_engine.run(strat, market, config)
    cash_growth, _ = market.accrual_factors()
    dec = strat._inside(market)
    monthly = period_excess_returns(result.nav, pd.Series(cash_growth, index=market.dates), dec)
    held = strat.decision_weights(market).abs().sum(axis=1) > 0
    keep = held.reindex(monthly.index).fillna(False).astype(bool)
    monthly = monthly[keep]
    if monthly.empty:
        return MethodRun(monthly, float("nan"))
    span = result.turnover.loc[monthly.index[0] :]
    years = max((span.index[-1] - span.index[0]).days / 365.25, 1e-9)
    return MethodRun(monthly, float(span.sum() / years))


@dataclass(frozen=True)
class SetResult:
    """Monthly returns per cost multiplier (columns = methods), turnover at 1x, failures."""

    monthly: dict[float, pd.DataFrame]
    turnover: pd.Series
    failures: dict[str, list[str]]
    strategies: dict[str, AllocationPortfolio]


def run_methods(market: Market, methods: dict[str, Allocator], config: BacktestConfig,
                schedule: pd.DatetimeIndex, cost_multipliers: tuple[float, ...] = (1.0,),
                window: int | None = d.WINDOW, assets: tuple[str, ...] = d.ASSETS,
                min_assets: int = d.MIN_ASSETS) -> SetResult:  # fmt: skip
    """Run every method at each cost multiplier. The engine's look-ahead check runs at 1x."""
    out: dict[float, dict[str, pd.Series]] = {m: {} for m in cost_multipliers}
    turnover: dict[str, float] = {}
    strategies: dict[str, AllocationPortfolio] = {}
    for name, method in methods.items():
        strat = AllocationPortfolio(method, schedule, window, assets, min_assets)
        for mult in cost_multipliers:
            checks = config.lookahead_checks if mult == 1.0 else 0
            cfg = replace(config, costs=config.costs.scaled(mult), lookahead_checks=checks)
            r = run_one(market, strat, cfg)
            out[mult][name] = r.monthly
            if mult == 1.0:
                turnover[name] = r.turnover
        strat.decision_weights(market)  # the full-market answer, for the failure count
        strategies[name] = strat
        log.info("%s: %d failures", name, len(strat.failures))
    return SetResult({m: pd.DataFrame(s) for m, s in out.items()}, pd.Series(turnover),
                     {n: s.failures for n, s in strategies.items()}, strategies)  # fmt: skip


def common(monthly: pd.DataFrame) -> pd.DataFrame:
    """Months on which every method has a return (the test sample)."""
    return monthly.dropna(how="any")


def h1_table(monthly: pd.DataFrame) -> pd.DataFrame:
    """Each method against 1/N: Ledoit-Wolf two-sided p-values, Holm across the methods.
    Sharpe ratios are annualised (monthly x sqrt 12)."""
    m = common(monthly)
    rows = {}
    for name in m.columns.drop(BENCHMARK):
        r = sharpe_difference(m[name].to_numpy(), m[BENCHMARK].to_numpy(), block=d.SHARPE_BLOCK,
                              reps=d.SHARPE_REPS, seed=d.SHARPE_SEED)  # fmt: skip
        rows[name] = {"sharpe_method": r.sharpe_a * np.sqrt(MONTHS),
                      "sharpe_1n": r.sharpe_b * np.sqrt(MONTHS),
                      "difference": r.difference * np.sqrt(MONTHS),
                      "p_value": r.p_value}  # fmt: skip
    table = pd.DataFrame(rows).T
    table["p_holm"] = holm(table["p_value"].to_numpy())
    beats = (table["p_holm"] < 0.05) & (table["difference"] > 0)
    loses = (table["p_holm"] < 0.05) & (table["difference"] < 0)
    table["verdict"] = np.where(beats, "beats 1/N",
                                np.where(loses, "loses to 1/N", "not significant"))  # fmt: skip
    table["months"] = len(m)
    table.index.name = "method"
    return table


def h2_h3(monthly: pd.DataFrame) -> dict[str, float | str]:
    """Deflated Sharpe of the best method over the trials, and PBO by CSCV."""
    m = common(monthly)
    srs = {str(c): sharpe_stats(m[c].to_numpy()) for c in m.columns}
    best = max(srs, key=lambda c: srs[c].sharpe)
    s = srs[best]
    var = float(np.var([v.sharpe for v in srs.values()], ddof=1))
    n_eff = effective_number_of_trials(m.to_numpy())
    dsr = deflated_sharpe(s.sharpe, s.n_obs, s.skew, s.kurtosis, var, n_eff)
    pbo = cscv(m.to_numpy(), n_blocks=d.PBO_BLOCKS)
    return {"best": best, "best_sharpe_annual": s.sharpe * float(np.sqrt(MONTHS)),
            "dsr": float(dsr.dsr), "sr_threshold_annual": float(dsr.threshold) * np.sqrt(MONTHS),
            "n_trials_effective": n_eff, "pbo": float(pbo.pbo), "months": len(m),
            "first_month": f"{m.index[0]:%Y-%m-%d}",
            "last_month": f"{m.index[-1]:%Y-%m-%d}"}  # fmt: skip


def describe_table(monthly: pd.DataFrame) -> pd.DataFrame:
    """Annualised statistics per method on the common months, and before and after the
    split (the split month counts as before)."""
    m = common(monthly)
    rows: dict[str, dict[str, float]] = {}
    for c in m.columns:
        x = m[c]
        rows[str(c)] = {**describe(x),
                        **{f"{k} to 2008": v for k, v in describe(x[x.index <= d.SPLIT]).items()},
                        **{f"{k} from 2009": v for k, v in describe(x[x.index > d.SPLIT]).items()},
                        }  # fmt: skip
    out = pd.DataFrame(rows).T
    out.index.name = "method"
    return out


def cost_table(res: SetResult) -> pd.DataFrame:
    """Annualised net Sharpe on the common months at each cost multiplier."""
    rows = {f"x{mult:g}": common(m).apply(lambda s: describe(s)["sharpe"])
            for mult, m in res.monthly.items()}  # fmt: skip
    out = pd.DataFrame(rows)
    out.index.name = "method"
    return out


def _risk_by_class(w: pd.Series, win: np.ndarray, live: list[str]) -> float:
    """Share of portfolio risk from the bond indices, with the window's sample covariance."""
    cov = estimate_cov(win, "sample")
    shares = pd.Series(risk_shares(w.reindex(live).to_numpy(), cov), index=live)
    return float(shares[[a for a in live if a.startswith("UST")]].sum())


def positions(market: Market, res: SetResult) -> pd.DataFrame:
    """Per method, averaged over held decisions: assets held, largest weight, weight in the
    bond indices, share of risk from the bond indices, the 2-year index weight; and the
    engine's traded notional per year at 1x costs."""
    rows = {}
    for name, strat in res.strategies.items():
        w = strat.decision_weights(market)
        held = w[w.abs().sum(axis=1) > 0]
        dec = strat._inside(market)
        rets = d.monthly_excess(market, dec)[list(strat.assets)]
        bond_risk = []
        pos: dict[object, int] = {t: i for i, t in enumerate(dec)}
        for t, row in held.iterrows():
            live = [a for a in strat.assets if row[a] > HELD]
            i = pos[t]
            bond_risk.append(_risk_by_class(row, strat._window(rets, i, live), live))
        bonds = [a for a in held.columns if a.startswith("UST")]
        rows[name] = {
            "assets held": float((held > HELD).sum(axis=1).mean()),
            "max weight": float(held.max(axis=1).mean()),
            "bond weight": float(held[bonds].sum(axis=1).mean()),
            "bond risk share": float(np.mean(bond_risk)),
            "2Y weight": float(held["UST2Y_TR"].mean()) if "UST2Y_TR" in held else 0.0,
            "turnover a year": float(res.turnover[name]),
            "failures": float(len(strat.failures)),
        }  # fmt: skip
    out = pd.DataFrame(rows).T
    out.index.name = "method"
    return out


def sharpe_vs_benchmark(monthly: pd.DataFrame) -> pd.DataFrame:
    """Exploratory: annualised Sharpe of each method, its difference from 1/N and the
    unadjusted Ledoit-Wolf p-value, on the common months. No family-wise claim."""
    m = common(monthly)
    rows = {}
    for name in m.columns:
        row = {"sharpe": describe(m[name])["sharpe"], "months": float(len(m))}
        if name != BENCHMARK and BENCHMARK in m.columns:
            r = sharpe_difference(m[name].to_numpy(), m[BENCHMARK].to_numpy(),
                                  block=d.SHARPE_BLOCK, reps=d.SHARPE_REPS,
                                  seed=d.SHARPE_SEED)  # fmt: skip
            row |= {"difference": r.difference * np.sqrt(MONTHS), "p_value": r.p_value}
        rows[str(name)] = row
    out = pd.DataFrame(rows).T
    out.index.name = "method"
    return out
