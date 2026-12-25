"""Proper scores, CORP calibration, PIT and Berkowitz (Pillar 12, step 12.2): known answers."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest
from forecast_helpers import make_forecast, make_resolution
from scipy import stats
from scipy.optimize import isotonic_regression
from scipy.special import expit, logit

from quant_research.forecast import calibration as cal
from quant_research.forecast import scores
from quant_research.forecast.errors import InvalidForecastError
from quant_research.forecast.evaluate import score_ledger
from quant_research.forecast.ledger import Ledger
from quant_research.forecast.pit import berkowitz, berkowitz_z, pit_normal, pit_t, z_normal, z_t
from quant_research.forecast.records import DistributionForecast, QuantileForecast


def calibrated(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, n)
    return p, (rng.random(n) < p).astype(float)


# --------------------------------------------------------------------------- scores


def test_brier_known_values() -> None:
    assert np.allclose(scores.brier([0.0, 1.0, 0.7, 0.2], [0, 1, 1, 1]), [0, 0, 0.09, 0.64])
    _, y = calibrated(5_000, 1)
    ybar = y.mean()
    # the climatological forecast scores ybar(1 - ybar) on average, exactly
    assert scores.brier(np.full_like(y, ybar), y).mean() == pytest.approx(ybar * (1 - ybar))


def test_log_scores_known_values() -> None:
    assert scores.log_score_binary([0.8], [1])[0] == pytest.approx(-np.log(0.8))
    assert scores.log_score_binary([1.0], [1])[0] == 0.0
    with pytest.raises(InvalidForecastError, match="inf"):
        scores.log_score_binary([0.0], [1])
    s = 0.3
    assert scores.log_score_normal(0.0, 0.0, s)[0] == pytest.approx(
        0.5 * np.log(2 * np.pi) + np.log(s)
    )
    # Student-t with huge df is the normal
    assert scores.log_score_t(0.4, 0.0, s, 1e7)[0] == pytest.approx(
        scores.log_score_normal(0.4, 0.0, s)[0], rel=1e-6
    )


def test_pinball_is_minimised_by_the_sample_quantile() -> None:
    y = np.random.default_rng(2).standard_normal(4_001)
    tau = 0.1
    grid = np.linspace(-2.5, 0.0, 2_501)
    losses = [scores.pinball(y, np.full_like(y, q), tau).mean() for q in grid]
    best = grid[int(np.argmin(losses))]
    assert best == pytest.approx(np.quantile(y, tau, method="inverted_cdf"), abs=1e-3)
    assert scores.pinball([1.0], [0.0], 0.1)[0] == pytest.approx(0.1)
    assert scores.pinball([-1.0], [0.0], 0.1)[0] == pytest.approx(0.9)


def test_fz0_prefers_the_true_var_and_es() -> None:
    alpha = 0.025
    var, es = scores.normal_var_es(alpha)
    assert var == pytest.approx(-1.959964, abs=1e-6)
    assert es == pytest.approx(-2.337803, abs=1e-6)  # phi(1.96) / 0.025
    y = np.random.default_rng(3).standard_normal(400_000)
    truth = scores.fz0(y, var, es, alpha).mean()
    for dv, de in [(0.2, 0.2), (-0.2, -0.2), (0.0, 0.3), (0.0, -0.3), (0.3, 0.0)]:
        v, e = var + dv, min(es + de, var + dv)
        assert scores.fz0(y, v, e, alpha).mean() > truth


def test_bad_score_inputs_raise() -> None:
    with pytest.raises(InvalidForecastError):
        scores.brier([1.2], [1])
    with pytest.raises(InvalidForecastError):
        scores.brier([0.5], [2])
    with pytest.raises(InvalidForecastError):
        scores.brier([0.5, 0.5], [1])
    with pytest.raises(InvalidForecastError):
        scores.brier([np.nan], [1])
    with pytest.raises(InvalidForecastError):
        scores.log_score_normal(0.0, 0.0, 0.0)
    with pytest.raises(InvalidForecastError):
        scores.pinball([0.0], [0.0], 1.0)
    with pytest.raises(InvalidForecastError, match="ES <= VaR < 0"):
        scores.fz0([0.0], -1.0, -0.5, 0.05)
    with pytest.raises(InvalidForecastError):
        scores.fz0([0.0], 0.5, -1.0, 0.05)


# --------------------------------------------------------------------------- CORP


def plain_pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Textbook pool-adjacent-violators, used only to check scipy's."""
    blocks: list[list[float]] = []  # [mean, weight, count]
    for yi, wi in zip(y, w, strict=True):
        blocks.append([float(yi), float(wi), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([np.full(int(c), m) for m, _, c in blocks])


def test_scipy_pav_matches_a_plain_implementation() -> None:
    rng = np.random.default_rng(4)
    for _ in range(20):
        y, w = rng.normal(size=60), rng.uniform(0.5, 3, 60)
        assert np.allclose(isotonic_regression(y, weights=w).x, plain_pav(y, w), atol=1e-12)


def test_tied_forecasts_share_one_recalibrated_value() -> None:
    p = np.array([0.3, 0.3, 0.3, 0.6, 0.6, 0.9])
    y = np.array([1, 0, 0, 0, 0, 1.0])
    rel = cal.reliability(p, y)
    assert np.allclose(rel.forecast, [0.3, 0.6, 0.9]) and np.allclose(rel.count, [3, 2, 1])
    # 0.3 -> 1/3 and 0.6 -> 0 violate order, so they pool to 1/5
    assert np.allclose(rel.observed, [0.2, 0.2, 1.0])
    assert np.allclose(rel.recalibrated, [0.2, 0.2, 0.2, 0.2, 0.2, 1.0])


@pytest.mark.parametrize("score", ["brier", "log"])
def test_decomposition_identity_holds_exactly(score: cal.ScoreName) -> None:
    p, y = calibrated(3_000, 5)
    over = expit(2.0 * logit(p))
    for q in (p, over, np.round(p, 1).clip(0.05, 0.95)):  # rounding makes ties
        d = cal.decompose(q, y, score)
        assert d.score == pytest.approx(d.mcb - d.dsc + d.unc, abs=1e-12)
        assert d.mcb >= -1e-15 and d.dsc >= -1e-15


def test_brier_uncertainty_and_climatology() -> None:
    _, y = calibrated(2_000, 6)
    ybar = y.mean()
    d = cal.decompose(np.full_like(y, ybar), y)
    assert d.unc == pytest.approx(ybar * (1 - ybar), abs=1e-15)
    assert d.mcb == pytest.approx(0.0, abs=1e-15) and d.dsc == pytest.approx(0.0, abs=1e-15)


def test_perfect_forecaster_has_full_discrimination() -> None:
    y = np.array([0, 1, 1, 0, 1.0])
    d = cal.decompose(y, y)
    assert d.score == 0.0 and d.mcb == pytest.approx(0.0) and d.dsc == pytest.approx(d.unc)


def test_calibrated_forecaster_has_mcb_near_zero_and_overconfident_does_not() -> None:
    p, y = calibrated(200_000, 7)
    good = cal.decompose(p, y)
    bad = cal.decompose(expit(2.0 * logit(p)), y)
    assert good.mcb < 5e-4
    assert bad.mcb > 20 * good.mcb
    # same ranking of outcomes, so the same discrimination: PAV is invariant to monotone maps
    assert bad.dsc == pytest.approx(good.dsc, abs=1e-12)


def test_mcb_test_has_size_and_power() -> None:
    rng = np.random.default_rng(8)
    pvals_good, pvals_bad = [], []
    for seed in range(60):
        p, y = calibrated(300, 100 + seed)
        pvals_good.append(cal.mcb_test(p, y, rng, n_sim=99))
        pvals_bad.append(cal.mcb_test(expit(2.5 * logit(p)), y, rng, n_sim=99))
    assert np.mean(np.array(pvals_good) < 0.05) <= 0.15
    assert np.mean(np.array(pvals_bad) < 0.05) >= 0.8


# --------------------------------------------------------------------------- PIT


def test_pit_of_the_true_distribution_is_uniform() -> None:
    rng = np.random.default_rng(9)
    s = rng.uniform(0.5, 2.0, 20_000)
    y = rng.standard_normal(20_000) * s
    u = pit_normal(y, 0.0, s)
    assert stats.kstest(u, "uniform").pvalue > 0.01
    narrow = pit_normal(y, 0.0, 0.7 * s)
    assert stats.kstest(narrow, "uniform").pvalue < 1e-6
    assert pit_t(0.0, 0.0, 1.0, 5.0)[0] == pytest.approx(0.5)


def test_berkowitz_size_and_power() -> None:
    rng = np.random.default_rng(10)
    reject_good = reject_narrow = 0
    reps = 400
    for _ in range(reps):
        z = rng.standard_normal(250)
        reject_good += berkowitz(stats.norm.cdf(z)).p_value < 0.05
        reject_narrow += berkowitz(stats.norm.cdf(z / 0.8)).p_value < 0.05
    assert 0.025 <= reject_good / reps <= 0.08
    assert reject_narrow / reps >= 0.9


def test_berkowitz_recovers_ar1_parameters() -> None:
    rng = np.random.default_rng(11)
    z = np.empty(20_000)
    z[0] = 0.0
    for t in range(1, z.size):
        z[t] = 0.3 + 0.5 * (z[t - 1] - 0.3) + 0.9 * rng.standard_normal()
    res = berkowitz(stats.norm.cdf(z))
    assert res.rho == pytest.approx(0.5, abs=0.02)
    assert res.mu == pytest.approx(0.3, abs=0.03)
    assert res.sigma2 == pytest.approx(0.81, abs=0.03)
    assert res.p_value < 1e-10


def test_berkowitz_refuses_impossible_pit_values() -> None:
    u = np.full(30, 0.5)
    u[3] = 1.0
    with pytest.raises(InvalidForecastError, match="strictly inside"):
        berkowitz(u)
    with pytest.raises(InvalidForecastError, match="at least"):
        berkowitz([0.5] * 5)


# --------------------------------------------------------------------------- ledger bridge


def test_scoring_reads_the_ledger_and_skips_sealed_entries(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "l.jsonl")
    t = datetime(2027, 1, 4, 12, tzinfo=UTC)
    ledger.append_forecast(make_forecast("p"))
    quant = QuantileForecast((0.1, 0.9), (2.0, 4.0))
    dist = DistributionForecast("normal", {"loc": 3.0, "scale": 0.2})
    ledger.append_forecast(make_forecast("q", at=t.replace(minute=1), payload=quant))
    ledger.append_forecast(make_forecast("d", at=t.replace(minute=2), payload=dist))
    ledger.append_forecast(make_forecast("s", at=t.replace(minute=3), opens_on=date(2029, 1, 1)))
    for fid in ("p", "q", "d"):
        ledger.append_resolution(make_resolution(fid, value=3.1))
    rows = {r.forecast_id: r for r in score_ledger(ledger, date(2027, 3, 1))}
    assert set(rows) == {"p", "q", "d"}  # the sealed forecast is not even resolvable yet
    assert rows["p"].outcome == 1 and rows["p"].brier == pytest.approx(0.36)
    expected_pinball = np.mean([0.1 * 1.1, 0.1 * 0.9])  # y above q10, below q90
    assert rows["q"].pinball == pytest.approx(expected_pinball)
    assert rows["d"].pit == pytest.approx(stats.norm.cdf(0.5))


def test_normal_scores_match_the_pit_and_do_not_saturate() -> None:
    y = np.array([-0.3, 0.0, 0.7, 2.0])
    assert np.allclose(z_normal(y, 0.1, 0.5), stats.norm.ppf(pit_normal(y, 0.1, 0.5)))
    assert np.allclose(z_t(y, 0.1, 0.5, 6.0), stats.norm.ppf(pit_t(y, 0.1, 0.5, 6.0)))
    far = np.array([-40.0, 40.0])
    assert np.all(np.isfinite(z_t(far, 0.0, 1.0, 5.0)))  # the PIT is 0 and 1 in floats here
    assert z_t(far, 0.0, 1.0, 5.0)[1] == pytest.approx(-z_t(far, 0.0, 1.0, 5.0)[0])
    res = berkowitz_z(np.r_[np.random.default_rng(12).standard_normal(200), 12.0])
    assert np.isfinite(res.lr)
