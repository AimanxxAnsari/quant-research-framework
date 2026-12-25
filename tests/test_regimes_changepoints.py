"""Pillar 13 step 2: PELT, Bayesian online change points and the volatility-threshold rule."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from quant_research.errors import InvalidParameterError
from quant_research.regimes.changepoints import (
    BocpdConfig,
    PeltConfig,
    bocpd,
    optimal_partitioning,
    pelt,
)
from quant_research.regimes.evaluate import score_alarms
from quant_research.regimes.simulate import piecewise_normal
from quant_research.regimes.threshold import ThresholdConfig, vol_threshold
from quant_research.vol.baselines import Ewma

# a calm year, a turbulent spell, calm again, then a mean shift with the same volatility
SEGMENTS = [(500, 0.0, 0.005), (300, 0.0, 0.015), (700, 0.0, 0.007), (400, 0.002, 0.007)]


def test_bad_settings_are_refused() -> None:
    with pytest.raises(InvalidParameterError):
        PeltConfig(min_size=1)
    with pytest.raises(InvalidParameterError):
        BocpdConfig(var0=-1.0)
    with pytest.raises(InvalidParameterError):
        piecewise_normal([(10, 0.0, 0.0)], np.random.default_rng(0))


# ---- PELT ------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_pelt_equals_optimal_partitioning(seed: int) -> None:
    x, _ = piecewise_normal([(150, 0, 0.01), (100, 0, 0.03), (150, 0.01, 0.01)],
                            np.random.default_rng(seed))  # fmt: skip
    for cfg in (PeltConfig(), PeltConfig(penalty=5.0, min_size=5)):
        assert pelt(x, cfg) == optimal_partitioning(x, cfg)


def test_pelt_finds_variance_changes_close_to_the_truth() -> None:
    errors = []
    for seed in range(10):
        x, changes = piecewise_normal(SEGMENTS[:3], np.random.default_rng(seed))
        found = pelt(x)
        sc = score_alarms(found, changes, x.size, window=30, before=30)
        assert sc.detected == 1.0
        assert sc.false_alarms == 0
        errors.extend(np.abs(sc.delays))
    assert np.median(errors) <= 5


def test_pelt_finds_no_change_in_pure_noise() -> None:
    hits = [len(pelt(np.random.default_rng(s).normal(0, 0.01, 2000))) for s in range(10)]
    assert sum(hits) <= 1


def test_pelt_matches_ruptures() -> None:
    rpt = pytest.importorskip("ruptures")  # test-only cross-check (needs the dev dependency)
    x, _ = piecewise_normal(SEGMENTS, np.random.default_rng(7))
    pen = 3 * math.log(x.size)
    algo = rpt.Pelt(model="normal", min_size=10, jump=1).fit(x.reshape(-1, 1))
    theirs = algo.predict(pen=pen)[:-1]
    assert pelt(x, PeltConfig(penalty=pen)) == theirs


# ---- BOCPD -----------------------------------------------------------------------------------


def test_bocpd_without_changes_is_the_conjugate_predictive() -> None:
    # with a tiny hazard every run continues, so the predictive is the Normal-Gamma posterior
    # predictive of all days so far: a Student t in closed form
    x = np.random.default_rng(1).normal(0.001, 0.01, 200)
    cfg = BocpdConfig(var0=1e-4, hazard_days=1e12, kappa0=2.0, alpha0=3.0, max_run=500)
    res = bocpd(x, cfg)
    mu, kappa, alpha, beta = 0.0, 2.0, 3.0, 3.0e-4
    for t, xt in enumerate(x):
        scale = math.sqrt(beta * (kappa + 1) / (alpha * kappa))
        expected = stats.t.logpdf(xt, df=2 * alpha, loc=mu, scale=scale)
        assert res.log_pred[t] == pytest.approx(expected, abs=1e-9)
        beta += kappa * (xt - mu) ** 2 / (2 * (kappa + 1))
        mu = (kappa * mu + xt) / (kappa + 1)
        kappa, alpha = kappa + 1, alpha + 0.5
    assert res.alarms == []


def test_bocpd_never_looks_ahead() -> None:
    x, _ = piecewise_normal(SEGMENTS, np.random.default_rng(2))
    cfg = BocpdConfig(var0=float(np.var(x[:250])))
    full = bocpd(x, cfg)
    for cut in (100, 520, 900, 1600):
        part = bocpd(x[: cut + 1], cfg)
        assert part.map_run[-1] == full.map_run[cut]
        assert part.log_pred[-1] == pytest.approx(full.log_pred[cut], abs=1e-12)
        assert part.alarms == [a for a in full.alarms if a <= cut]


def test_truncating_run_lengths_changes_little() -> None:
    x, _ = piecewise_normal(SEGMENTS[:3], np.random.default_rng(3))
    v0 = float(np.var(x[:250]))
    wide = bocpd(x, BocpdConfig(var0=v0, max_run=2000))
    short = bocpd(x, BocpdConfig(var0=v0, max_run=400))
    assert wide.alarms == short.alarms


def test_bocpd_detection_delay_and_false_alarms() -> None:
    delays, false, n = [], 0, 0
    for seed in range(10):
        x, changes = piecewise_normal(SEGMENTS[:3], np.random.default_rng(100 + seed))
        res = bocpd(x, BocpdConfig(var0=float(np.var(x[:250]))))
        sc = score_alarms(res.alarms, changes, x.size)
        delays.extend(sc.delays)
        false += sc.false_alarms
        n += x.size
    d = np.array(delays)
    assert np.mean(np.isfinite(d)) >= 0.9  # a tripling or halving of volatility is found
    assert np.nanmedian(d) <= 20
    assert 1000 * false / n < 3.0


def test_bocpd_false_alarms_in_pure_noise_are_rare() -> None:
    days, alarms = 0, 0
    for seed in range(4):
        x = np.random.default_rng(200 + seed).normal(0, 0.01, 3000)
        alarms += len(bocpd(x, BocpdConfig(var0=1e-4)).alarms)
        days += x.size
    assert 1000 * alarms / days < 2.0


# ---- scoring and the threshold rule ----------------------------------------------------------


def test_alarm_scoring_follows_its_definition() -> None:
    sc = score_alarms([5, 105, 107, 400], [100, 300], n_days=1000, window=63)
    assert list(sc.delays[:1]) == [5.0] and math.isnan(sc.delays[1])
    assert sc.false_alarms == 3 and sc.false_per_1000 == 3.0
    early = score_alarms([98], [100], n_days=500, window=10, before=5)
    assert list(early.delays) == [-2.0]


def test_vol_threshold_uses_the_pillar11_ewma_and_no_future() -> None:
    x, _ = piecewise_normal(SEGMENTS, np.random.default_rng(4))
    reg = vol_threshold(x)
    ewma = Ewma().fit(x).forecast(x, 20, (1,))[:, 0]
    assert np.allclose(reg.next_var[20:], ewma)
    cfg = ThresholdConfig()
    first = cfg.init_window - 1 + cfg.min_history - 1
    assert np.isnan(reg.turbulent[:first]).all() and not np.isnan(reg.turbulent[first:]).any()
    for cut in (400, 900, 1500):
        assert vol_threshold(x[: cut + 1]).turbulent[-1] == reg.turbulent[cut]


def test_vol_threshold_flags_the_turbulent_spell() -> None:
    x, _ = piecewise_normal(SEGMENTS[:3], np.random.default_rng(5))
    turb = vol_threshold(x).turbulent
    assert np.nanmean(turb[530:800]) > 0.9  # once the EWMA has caught up with the spell
