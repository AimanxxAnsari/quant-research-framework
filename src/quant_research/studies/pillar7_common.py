"""What every Pillar 7 portfolio study shares: the pre-registered dates, monthly returns of a
strategy between decision fills, the test summary, and the cost and sub-period variants
(pre-registration sections 4 and 7)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Protocol

import pandas as pd

from quant_research.backtest import weights_engine
from quant_research.backtest.config import BacktestConfig
from quant_research.backtest.market import Market
from quant_research.trend.calendar import month_ends
from quant_research.trend.evaluate import describe, mean_test, period_excess_returns

HISTORY_END = pd.Timestamp("2026-12-31")  # the forward holdout starts on 2027-01-01
LAST_DECISION = pd.Timestamp("2026-11-30")
SPLIT = pd.Timestamp("2008-12-31")  # before / after, reported alongside
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 3.0)


class DecisionStrategy(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def decisions(self) -> pd.DatetimeIndex: ...

    def decision_weights(self, market: Market) -> pd.DataFrame: ...

    def target_weights(self, market: Market) -> pd.DataFrame: ...


def decisions_for(market: Market) -> pd.DatetimeIndex:
    """Month ends of the full calendar, up to the last pre-registered decision."""
    dec = month_ends(market.dates)
    return pd.DatetimeIndex(dec[dec <= LAST_DECISION])


def portfolio_months(market: Market, strategy: DecisionStrategy,
                     config: BacktestConfig) -> pd.Series:  # fmt: skip
    """Monthly net excess returns, only for months the portfolio held positions."""
    result = weights_engine.run(strategy, market, config)
    cash_growth, _ = market.accrual_factors()
    monthly = period_excess_returns(
        result.nav, pd.Series(cash_growth, index=market.dates), strategy.decisions
    )
    held = strategy.decision_weights(market).abs().sum(axis=1) > 0
    return monthly[held.reindex(monthly.index).fillna(False).astype(bool)]


def summary(monthly: pd.Series) -> dict[str, float]:
    test = mean_test(monthly)
    return {**describe(monthly), "mean_month": test.mean, "t": test.t, "p": test.p,
            "lags": float(test.lags), "first": monthly.index[0].year,
            "last": monthly.index[-1].year}  # fmt: skip


def variants(market: Market, make: Callable[[str], DecisionStrategy], weightings: Sequence[str],
             config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """For each weighting: rows at every cost multiplier, plus before and after ``SPLIT`` at
    1x costs; and the 1x monthly series. The look-ahead check runs on the 1x runs."""
    rows: dict[str, dict[str, float]] = {}
    series: dict[str, pd.Series] = {}
    for w in weightings:
        strat = make(w)
        for mult in COST_MULTIPLIERS:
            checks = config.lookahead_checks if mult == 1.0 else 0
            cfg = replace(config, costs=config.costs.scaled(mult), lookahead_checks=checks)
            m = portfolio_months(market, strat, cfg)
            rows[f"{w} x{mult:g}"] = summary(m)
            if mult == 1.0:
                series[w] = m
                rows[f"{w} x1 to 2008"] = summary(m[m.index <= SPLIT])
                rows[f"{w} x1 from 2009"] = summary(m[m.index > SPLIT])
    return pd.DataFrame(rows).T, pd.DataFrame(series)
