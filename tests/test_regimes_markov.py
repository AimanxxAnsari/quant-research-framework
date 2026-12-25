"""Pillar 13 step 1: Markov-switching filter, smoother, EM and Viterbi against known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from quant_research.errors import InvalidParameterError, MissingValuesError
from quant_research.regimes import (
    EMConfig,
    MarkovSwitchingParams,
    RefitSpec,
    RegimeEstimationError,
    fit_markov_switching,
    hamilton_filter,
    kim_smoother,
    realtime_probabilities,
    viterbi,
)
from quant_research.regimes.em import em_from
from quant_research.regimes.evaluate import accuracy, detection_delays, switches
from quant_research.validation.synthetic import regime_switching, stationary_distribution

MEANS, VOLS = (0.0005, -0.001), (0.007, 0.02)
P = ((0.99, 0.01), (0.03, 0.97))
TRUE = MarkovSwitchingParams(np.array(MEANS), np.array(VOLS), np.array(P))


@pytest.fixture(scope="module")
def sim() -> tuple[np.ndarray, np.ndarray]:
    return regime_switching(10_000, np.random.default_rng(13))


@pytest.fixture(scope="module")
def fitted(sim: tuple[np.ndarray, np.ndarray]):  # type: ignore[no-untyped-def]
    return fit_markov_switching(sim[0])


# ---- parameters and validation -------------------------------------------------------------


def test_bad_parameters_are_refused() -> None:
    with pytest.raises(InvalidParameterError):
        MarkovSwitchingParams(np.array([0.0, 0.0]), np.array([0.01, -0.01]), np.array(P))
    with pytest.raises(InvalidParameterError):
        MarkovSwitchingParams(np.zeros(2), np.ones(2), np.array([[0.9, 0.2], [0.1, 0.9]]))
    with pytest.raises(InvalidParameterError):
        MarkovSwitchingParams(np.zeros(2), np.ones(2), np.array(P), np.array([0.7, 0.7]))
    with pytest.raises(MissingValuesError):
        hamilton_filter(np.array([0.01, np.nan]), TRUE)


def test_default_initial_is_the_stationary_distribution() -> None:
    assert np.allclose(TRUE.start, stationary_distribution(P), atol=1e-12)
    assert np.allclose(TRUE.start, [0.75, 0.25])
    assert np.allclose(TRUE.expected_durations, [100.0, 1 / 0.03])


def test_sorting_by_variance_permutes_everything_consistently() -> None:
    swapped = TRUE.permuted([1, 0])
    assert swapped.sigmas[0] == 0.02 and swapped.transition[0, 0] == 0.97
    back = swapped.sorted_by_variance()
    for a, b in ((back.means, TRUE.means), (back.sigmas, TRUE.sigmas),
                 (back.transition, TRUE.transition), (back.start, TRUE.start)):  # fmt: skip
        assert np.allclose(a, b)


# ---- filter and smoother ---------------------------------------------------------------------


def test_filter_and_smoother_match_statsmodels_exactly(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x = sim[0][:3000]
    model = MarkovRegression(x, k_regimes=2, switching_variance=True)
    assert model.param_names == ["p[0->0]", "p[1->0]", "const[0]", "const[1]",
                                 "sigma2[0]", "sigma2[1]"]  # fmt: skip
    res = model.smooth(np.array([0.99, 0.03, *MEANS, VOLS[0] ** 2, VOLS[1] ** 2]))
    filt = hamilton_filter(x, TRUE)
    sm = kim_smoother(filt, TRUE)
    assert filt.loglik == pytest.approx(res.llf, abs=1e-8)
    assert np.allclose(filt.filtered, res.filtered_marginal_probabilities, atol=1e-10)
    assert np.allclose(filt.predicted, res.predicted_marginal_probabilities, atol=1e-10)
    assert np.allclose(sm.smoothed, res.smoothed_marginal_probabilities, atol=1e-10)


def test_one_state_reduces_to_a_normal_likelihood() -> None:
    x = np.random.default_rng(1).normal(0.001, 0.01, 500)
    one = MarkovSwitchingParams(np.array([0.001]), np.array([0.01]), np.ones((1, 1)))
    expected = -0.5 * np.sum(np.log(2 * np.pi * 1e-4) + ((x - 0.001) / 0.01) ** 2)
    assert hamilton_filter(x, one).loglik == pytest.approx(expected, rel=1e-12)


def test_long_samples_do_not_underflow() -> None:
    x, _ = regime_switching(200_000, np.random.default_rng(2))
    filt = hamilton_filter(x, TRUE)
    assert np.isfinite(filt.loglik)
    assert np.allclose(filt.filtered.sum(axis=1), 1.0)


def test_smoothed_equals_filtered_on_the_last_day(sim: tuple[np.ndarray, np.ndarray]) -> None:
    filt = hamilton_filter(sim[0], TRUE)
    sm = kim_smoother(filt, TRUE)
    assert np.allclose(sm.smoothed[-1], filt.filtered[-1])
    assert np.allclose(sm.smoothed.sum(axis=1), 1.0)
    # expected moves out of each state add up to the smoothed time spent there
    assert np.allclose(sm.joint_counts.sum(axis=1), sm.smoothed[:-1].sum(axis=0))


def test_filter_never_looks_ahead(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x = sim[0][:2000]
    full = hamilton_filter(x, TRUE).filtered
    for t in (0, 1, 500, 1234, 1999):
        assert np.allclose(hamilton_filter(x[: t + 1], TRUE).filtered[t], full[t], atol=1e-14)


def test_smoothed_is_more_accurate_than_filtered(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x, s = sim
    filt = hamilton_filter(x, TRUE)
    sm = kim_smoother(filt, TRUE)
    acc_f, acc_s = accuracy(filt.filtered, s), accuracy(sm.smoothed, s)
    assert acc_f > 0.9
    assert acc_s > acc_f + 0.01


def test_viterbi_agrees_with_smoothed_argmax(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x, s = sim
    path = viterbi(x, TRUE)
    sm = kim_smoother(hamilton_filter(x, TRUE), TRUE).smoothed
    assert np.mean(path == np.argmax(sm, axis=1)) > 0.97
    assert np.mean(path == s) > 0.95


def test_viterbi_finds_the_obvious_path() -> None:
    x = np.concatenate([np.full(50, 0.001), np.full(50, 0.05), np.full(50, -0.001)])
    path = viterbi(x, TRUE)
    assert (path[:50] == 0).all() and (path[50:100] == 1).all() and (path[100:] == 0).all()


# ---- detection delay -------------------------------------------------------------------------


def test_switches_and_delays_are_counted_as_defined() -> None:
    s = np.array([0] * 20 + [1] * 15 + [0] * 3 + [1] * 20)
    sw = switches(s, min_spell=10)
    assert [(w.day, w.new, w.length) for w in sw] == [(20, 1, 15), (38, 1, 20)]
    probs = np.zeros((s.size, 2))
    probs[:, 0] = 1.0
    probs[23:, :] = [0.2, 0.8]  # seen three days after the first switch
    delays = [d for _, d in detection_delays(probs, s, min_spell=10)]
    assert delays == [3.0, 0.0]


def test_filtered_detection_takes_a_few_days(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x, s = sim
    filt = hamilton_filter(x, TRUE)
    sm = kim_smoother(filt, TRUE)
    up_f = [d for w, d in detection_delays(filt.filtered, s) if w.new == 1]
    up_s = [d for w, d in detection_delays(sm.smoothed, s) if w.new == 1]
    # a calm-to-turbulent switch needs a few big days before the filter believes it;
    # the smoother, which sees the days after, is faster on average
    assert 0.5 < np.nanmedian(up_f) < 10
    assert np.nanmean(up_s) < np.nanmean(up_f)


# ---- EM --------------------------------------------------------------------------------------


def test_em_recovers_the_true_parameters(fitted, sim) -> None:  # type: ignore[no-untyped-def]
    p = fitted.params
    assert fitted.converged
    assert np.allclose(p.sigmas, VOLS, rtol=0.05)
    assert np.allclose(np.diag(p.transition), [0.99, 0.97], atol=0.01)
    # means are tiny next to the daily noise, so only a loose check (a few standard errors)
    se = np.array(VOLS) / np.sqrt(10_000 * stationary_distribution(P))
    assert np.all(np.abs(p.means - np.array(MEANS)) < 4 * se)
    assert fitted.loglik >= hamilton_filter(sim[0], TRUE).loglik - 1e-6


def test_em_likelihood_never_falls(sim: tuple[np.ndarray, np.ndarray]) -> None:
    start = MarkovSwitchingParams(np.zeros(2), np.array([0.005, 0.03]), np.array([[0.9, 0.1],
                                  [0.1, 0.9]]))  # fmt: skip
    fit = em_from(sim[0][:3000], start, EMConfig(max_iter=40))
    assert np.all(np.diff(fit.loglik_path) >= -1e-7)


def test_labels_do_not_depend_on_the_start(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x = sim[0][:4000]
    a = fit_markov_switching(x, start=TRUE)
    b = fit_markov_switching(x, start=TRUE.permuted([1, 0]))
    assert a.params.sigmas[0] < a.params.sigmas[1]
    assert np.allclose(a.params.sigmas, b.params.sigmas, rtol=1e-4)


def test_em_agrees_with_statsmodels_mle(fitted, sim) -> None:  # type: ignore[no-untyped-def]
    # statsmodels fits on percent returns, where its optimiser behaves (as arch does, ADR-0061)
    res = MarkovRegression(sim[0] * 100, k_regimes=2, switching_variance=True).fit(disp=False)
    sig = np.sqrt(np.asarray(res.params[4:6])) / 100
    order = np.argsort(sig)
    assert np.allclose(sig[order], fitted.params.sigmas, rtol=0.01)
    p00, p10 = res.params[0], res.params[1]
    stay = np.array([p00, 1 - p10])[order]
    assert np.allclose(stay, np.diag(fitted.params.transition), atol=0.002)
    # our first-day distribution is free, statsmodels ties it to the stationary one
    llf_dec = res.llf + sim[0].size * np.log(100)
    assert fitted.loglik == pytest.approx(llf_dec, abs=3.0)


def test_bic_prefers_one_state_on_normal_data() -> None:
    # with no regimes the likelihood is flat and EM crawls, so the iterations are capped;
    # BIC only needs the likelihood, which is already close to its maximum by then
    x = np.random.default_rng(5).normal(0, 0.01, 2000)
    one = fit_markov_switching(x, EMConfig(k=1))
    try:
        two = fit_markov_switching(x, EMConfig(k=2, max_iter=60, n_starts=0))
    except RegimeEstimationError:  # a collapsed second state is also a "no" answer
        return
    assert one.bic < two.bic


# ---- real time -------------------------------------------------------------------------------


def test_realtime_probabilities_never_look_ahead(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x = pd.Series(sim[0][:900])
    spec = RefitSpec(min_train=300, refit_every=50, warm_iter=20, em=EMConfig(n_starts=0))
    full = realtime_probabilities(x, spec)
    for cut in (299, 349, 420, 700):
        part = realtime_probabilities(x.iloc[: cut + 1], spec)
        assert np.allclose(part.filtered.iloc[-1], full.filtered.loc[cut], atol=1e-12)
        assert np.allclose(part.next_day.iloc[-1], full.next_day.loc[cut], atol=1e-12)
    assert len(full.refits) == 13 and full.failed_refits == 0
    assert (full.refits["sigma0"] < full.refits["sigma1"]).all()


def test_next_day_is_filtered_times_transition(sim: tuple[np.ndarray, np.ndarray]) -> None:
    x = pd.Series(sim[0][:600])
    spec = RefitSpec(min_train=300, refit_every=600, em=EMConfig(n_starts=0))
    rt = realtime_probabilities(x, spec)
    p = rt.refits.iloc[0]
    trans = np.array([[p["p00"], 1 - p["p00"]], [1 - p["p11"], p["p11"]]])
    assert np.allclose(rt.filtered.to_numpy() @ trans, rt.next_day.to_numpy(), atol=1e-10)
