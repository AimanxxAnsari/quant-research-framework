"""The pre-registered trial grid for the Pillar 4 study (PREREGISTRATION.md, sections 2 and 3).

Changing anything here after the ``pillar4-preregistration`` tag is a deviation and must be
recorded in the pre-registration's Deviations section. The 2026-12-07 deviation (public data
only) replaced the ETFs with PUBLIC and moved the development end to 2023-11-30.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

from quant_research.backtest import rules as R

DEV_END = "2023-11-30"
HOLDOUT_START = "2023-12-01"
FORWARD_NOT_BEFORE = "2027-12-01"  # holdout B, deviation 2026-12-07 point 6
WARMUP_DAYS = 252
SEED = 2026

# Public series (ADR-0017): one value a day, long/flat against buy-and-hold, close-only rules.
PUBLIC = ("UST2Y_TR", "UST5Y_TR", "UST10Y_TR", "UST30Y_TR")  # Brent removed, deviation 2026-12-07 b
CURRENCIES = ("EUR", "GBP", "AUD", "NZD", "JPY", "CHF", "CAD", "NOK", "SEK")


def _close_rules(asset: str, short: bool) -> Iterator[R.Rule]:
    for fast, slow in product((5, 10, 20, 50), (50, 100, 200)):
        if fast < slow:
            yield R.MACrossover(asset, short, fast=fast, slow=slow)
    for n in (50, 100, 200):
        yield R.PriceVsMA(asset, short, n=n)
    for n in (20, 50, 100, 200):
        yield R.ChannelBreakout(asset, short, n=n)
    for x in (0.01, 0.02, 0.05, 0.10):
        yield R.FilterRule(asset, short, x=x)
    for lookback in (21, 63, 126, 252):
        yield R.TimeSeriesMomentum(asset, short, lookback=lookback)
    for fast, slow, sig in ((12, 26, 9), (8, 17, 9), (5, 35, 5)):
        yield R.MACD(asset, short, fast=fast, slow=slow, signal_span=sig)
    for period, (lo, hi) in product((7, 14), ((30, 70), (20, 80))):
        yield R.RSIRule(asset, short, period=period, lower=lo, upper=hi)
    for n, k in product((20, 50), (1.5, 2.0, 2.5)):
        yield R.Bollinger(asset, short, n=n, k=k)


def _ohlc_rules(asset: str) -> Iterator[R.Rule]:
    for step, max_af in ((0.02, 0.2), (0.01, 0.1), (0.04, 0.4)):
        yield R.ParabolicSAR(asset, step=step, max_af=max_af)
    for candles in (1, 2, 3):
        yield R.HeikinAshi(asset, k=candles)
    for fast, slow in ((5, 34), (10, 50)):
        yield R.AwesomeOscillator(asset, fast=fast, slow=slow)
    for ratio, hold in product((2.0, 3.0), (5, 10, 20)):
        yield R.ShootingStar(asset, ratio=ratio, hold_days=hold)
    for days, width in product((5, 10), (0.3, 0.5, 0.7)):
        yield R.DualThrust(asset, n=days, k=width)
    for n in (14, 21):
        yield R.Stochastic(asset, n=n)


def rules_for(asset: str) -> list[R.Rule]:
    """All registered trials on one asset: public series long/flat, currencies long/short.

    The OHLC families (``_ohlc_rules``) stay defined but run on no asset since the 2026-12-07
    deviation: no public series has daily highs and lows."""
    if asset in CURRENCIES:
        return list(_close_rules(asset, short=True))
    if asset in PUBLIC:
        return list(_close_rules(asset, short=False))
    raise KeyError(f"{asset} is not in the pre-registered universe")


def trial_id(rule: R.Rule) -> str:
    """Stable, readable id, e.g. 'SPY|MA crossover|fast=10,slow=50'."""
    params = ",".join(f"{k}={v:g}" for k, v in rule.params.items())
    return f"{rule.asset}|{rule.family}|{params}"
