"""The synthetic bars behind the volatility-estimator comparison have the volatility we set."""

import numpy as np

from quant_research.stats import returns as ret
from quant_research.studies.pillar2 import OVERNIGHT_SHARE, TRUE_VOL, synthetic_bars


def test_synthetic_bars_are_seeded_and_well_formed() -> None:
    a, b = synthetic_bars(), synthetic_bars()
    assert a.equals(b)
    assert (a["high"] >= a[["open", "close"]].max(axis=1)).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1)).all()


def test_close_to_close_volatility_matches_the_target() -> None:
    r = ret.log_returns(synthetic_bars()["close"]).dropna()
    # 2519 daily returns: the sample vol has a standard error of about 1.4% of its value
    assert abs(r.std() * np.sqrt(252) / TRUE_VOL - 1) < 0.05


def test_overnight_share_of_variance_matches_the_target() -> None:
    bars = synthetic_bars()
    gap = np.log(bars["open"] / bars["close"].shift(1)).dropna()
    total = np.log(bars["close"]).diff().dropna()
    assert abs(gap.var() / total.var() - OVERNIGHT_SHARE) < 0.03
