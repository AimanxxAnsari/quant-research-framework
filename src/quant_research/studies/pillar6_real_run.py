"""Run the Pillar 6 trials on one asset: every half-year, every rule, with and without the stop.

For each trading half-year the signals come from ``pairs.halfyear`` (fitted on the 756 days
before it), become target weights, and run through the weights engine on that half-year alone
(``next_close`` fills; costs per section 5; every cost multiplier). The daily excess returns
over cash of all half-years are joined into one series per trial. Days outside the asset's
half-years are not part of the series; the family tests treat them as cash (excess 0).

Trial ids: ``<family>|<asset>|<rule>|<plain or stop>``.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from quant_research.backtest import loop_engine, weights_engine
from quant_research.backtest.config import BacktestConfig, CostModel
from quant_research.backtest.market import Market
from quant_research.backtest.summary import excess_returns
from quant_research.pairs.curve import treasury_cost_bps
from quant_research.pairs.halfyear import (
    TrialSignal,
    curve_half_year,
    fx_half_year,
    fx_weights,
)
from quant_research.pairs.ou import fit_ou
from quant_research.pairs.screen import engle_granger, johansen
from quant_research.studies.pillar6_real_data import (
    COST_MULTIPLIERS,
    INDEX_ID,
    N_FORM,
    FlyData,
    PairData,
    Window,
    segment,
)
from quant_research.validation.multiple_testing import holm

FX_BPS = 1.0
VARIANTS = ("plain", "stop")
SCREEN_LEVEL = 0.05


def base_config() -> BacktestConfig:
    return BacktestConfig(fill="next_close", costs=CostModel(bps={"etf": 0.0, "fx": FX_BPS}),
                          lookahead_checks=0)  # fmt: skip


@dataclass(frozen=True)
class FrameStrategy:
    """Pre-computed target weights, for re-running a segment on the loop engine."""

    targets: pd.DataFrame

    @property
    def name(self) -> str:
        return "pillar6 targets"

    def target_weights(self, market: Market) -> pd.DataFrame:
        return self.targets.reindex(market.dates).fillna(0.0)


@dataclass
class Collector:
    """Daily excess returns per trial and cost multiplier, plus activity counts."""

    returns: dict[float, dict[str, list[pd.Series]]] = field(default_factory=dict)
    activity: dict[str, dict[str, float]] = field(default_factory=dict)
    gaps: dict[str, float] = field(default_factory=dict)
    windows: list[dict[str, object]] = field(default_factory=list)

    def add(self, tid: str, mult: float, r: pd.Series) -> None:
        self.returns.setdefault(mult, {}).setdefault(tid, []).append(r)

    def count(self, tid: str, pos: np.ndarray, r: pd.Series, plain: np.ndarray) -> None:
        a = self.activity.setdefault(tid, {"days": 0.0, "days in position": 0.0,
                                           "round trips": 0.0, "winning trips": 0.0,
                                           "worst trip": 0.0, "stops": 0.0})  # fmt: skip
        # a decision at day t's close fills at day t+1's close and first earns day t+2
        held = np.concatenate([[0.0, 0.0], pos[:-2]])
        prev = np.concatenate([[0.0], pos[:-1]])
        rr = r.to_numpy()
        a["days"] += len(pos)
        a["days in position"] += float((held != 0).sum())
        for s in np.flatnonzero((pos != 0) & (prev != pos)):
            moved = np.flatnonzero(pos[s:] != pos[s])
            end = s + int(moved[0]) if len(moved) else len(pos)
            trip = float(rr[s + 2 : end + 2].sum())
            a["round trips"] += 1
            a["winning trips"] += trip > 0
            a["worst trip"] = min(a["worst trip"], trip)
        prev_plain = np.concatenate([[0.0], plain[:-1]])
        a["stops"] += float(((plain != 0) & (pos == 0) & (prev != 0) & (prev_plain == plain)).sum())

    def frames(self, mult: float) -> pd.DataFrame:
        return pd.DataFrame({k: pd.concat(v) for k, v in self.returns.get(mult, {}).items()})


def _run_segment(targets: pd.DataFrame, mkt: Market, cfg: BacktestConfig, col: Collector,
                 tid: str, check: bool) -> pd.Series:  # fmt: skip
    """Excess returns at every cost multiplier; the 1x series is returned."""
    out = None
    for mult in COST_MULTIPLIERS:
        c = replace(cfg, costs=cfg.costs.scaled(mult))
        res = weights_engine.simulate(targets, mkt, c)
        r = pd.Series(excess_returns(res, mkt), index=mkt.dates[1:])
        col.add(tid, mult, r)
        if mult == 1.0:
            out = r
            if check:
                loop = loop_engine.run(FrameStrategy(targets), mkt, c).nav.to_numpy()
                gap = float(np.max(np.abs(res.nav.to_numpy() / loop - 1.0)))
                col.gaps[tid] = max(col.gaps.get(tid, 0.0), gap)
    assert out is not None
    return out


def _record(col: Collector, tid_base: str, sig: TrialSignal, make_targets, mkt: Market,
            cfg: BacktestConfig, check: Collection[str]) -> dict[str, pd.Series]:  # fmt: skip
    got = {}
    for variant, pos in (("plain", sig.plain), ("stop", sig.stopped)):
        tid = f"{tid_base}|{variant}"
        # trading-day decisions go on rows 1.. of the segment; row 0 (day before) is flat
        targets = make_targets(np.concatenate([[0.0], pos]))
        r = _run_segment(targets, mkt, cfg, col, tid, tid in check)
        col.count(tid, pos, r, sig.plain)
        got[variant] = r
    return got


def pair_window(pd_: PairData, w: Window, family: str, col: Collector,
                check: Collection[str] = ()) -> dict[str, dict[str, pd.Series]]:  # fmt: skip
    """All seven FX trials of one pair in one half-year. Returns rule -> variant -> 1x series."""
    close = pd_.market.close[[pd_.y, pd_.x]].to_numpy()
    lp = np.log(close[w.form_start : w.last + 1])
    sigs = fx_half_year(lp[:, 0], lp[:, 1], N_FORM)
    mkt = segment(pd_.market, w)
    out = {}
    for rule, sig in sigs.items():
        beta = np.concatenate([[0.0], sig.beta])

        def targets(p: np.ndarray, b: np.ndarray = beta) -> pd.DataFrame:
            wy, wx = fx_weights(p, b)
            return pd.DataFrame({pd_.y: wy, pd_.x: wx}, index=mkt.dates)

        out[rule] = _record(col, f"{family}|{pd_.name}|{rule}", sig, targets, mkt,
                            base_config(), check)  # fmt: skip
    return out


def pair_descriptives(pd_: PairData, w: Window) -> dict[str, object]:
    """Section 6 descriptives on one formation window (not tests)."""
    close = pd_.market.close[[pd_.y, pd_.x]].to_numpy()
    lp = np.log(close[w.form_start : w.first])
    eg = engle_granger(lp[:, 0], lp[:, 1])
    spread = lp[:, 0] - eg.alpha - eg.beta * lp[:, 1]
    return {"asset": pd_.name, "window": w.label, "eg_p": eg.p_value,
            "johansen_rank": johansen(lp).rank, "half_life": fit_ou(spread).half_life}  # fmt: skip


def fly_window(fd: FlyData, w: Window, col: Collector,
               check: Collection[str] = ()) -> dict[str, dict[str, pd.Series]]:  # fmt: skip
    """The three butterfly trials in one half-year."""
    ylds = fd.yields.to_numpy()[w.form_start : w.last + 1]
    hy = curve_half_year(ylds, np.array(fd.legs, dtype=float), N_FORM)
    mkt = segment(fd.market, w)
    cols = [INDEX_ID[t] for t in fd.legs]
    costs = {c: treasury_cost_bps(t, float(d)) for c, t, d in zip(cols, fd.legs, hy.durations,
                                                                 strict=True)}  # fmt: skip
    cfg = replace(base_config(), costs=CostModel(bps={"etf": 0.0, "fx": FX_BPS}, asset_bps=costs))
    col.windows.append(
        {
            "asset": fd.name,
            "window": w.label,
            **{f"cost {t}y bp": costs[c] for c, t in zip(cols, fd.legs, strict=True)},
        }
    )

    def targets(p: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(np.outer(p, hy.bond_weights), index=mkt.dates, columns=cols)

    return {rule: _record(col, f"curve|{fd.name}|{rule}", sig, targets, mkt, cfg, check)
            for rule, sig in hy.signals.items()}  # fmt: skip


def screen_select(pairs: dict[str, PairData], label: str,
                  windows: dict[str, dict[str, Window]]) -> list[str]:  # fmt: skip
    """Pairs that pass Engle-Granger (y on x) at Holm-adjusted p < 0.05 among every pair with
    a complete window this half-year."""
    names = [n for n in pairs if label in windows[n]]
    if not names:
        return []
    p = []
    for n in names:
        d, w = pairs[n], windows[n][label]
        lp = np.log(d.market.close[[d.y, d.x]].to_numpy()[w.form_start : w.first])
        p.append(engle_granger(lp[:, 0], lp[:, 1]).p_value)
    adj = holm(np.array(p))
    return [n for n, a in zip(names, adj, strict=True) if a < SCREEN_LEVEL]
