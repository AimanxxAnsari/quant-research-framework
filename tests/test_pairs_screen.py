"""Pair tests: hand-checked values, known answers on simulated pairs, and false-positive rates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from quant_research.errors import (
    EmptySeriesError,
    InvalidParameterError,
    MisalignedDataError,
    MissingValuesError,
)
from quant_research.pairs.screen import (
    OL_RESTRICTED_TRACE,
    eg_screen,
    engle_granger,
    engle_granger_both,
    johansen,
    ssd,
)
from quant_research.pairs.simulate import PairSpec, simulate_pair
from quant_research.stats import mean_reversion


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def walks(n: int, k: int, seed: int) -> np.ndarray:
    return np.cumsum(rng(seed).normal(0.0, 0.01, (n, k)), axis=0)


# ---------------------------------------------------------------- distance


def test_ssd_by_hand() -> None:
    t = np.arange(40, dtype=float)
    df = pd.DataFrame({"a": 1.0 + t, "b": 5.0 + t + (t % 2), "c": 2.0 + 2 * t})
    out = ssd(df)
    # a and b differ by 0 or 1 after normalising: 20 ones; a and c differ by t
    assert out[("a", "b")] == 20.0
    assert out[("a", "c")] == float(np.sum(t**2))
    assert out.index[0] == ("a", "b")
    assert out.is_monotonic_increasing


def test_ssd_misses_a_true_pair_with_a_hedge_ratio_far_from_one() -> None:
    # a cointegrated pair with beta = 3 looks further apart than two unrelated quiet walks
    p = simulate_pair(PairSpec(n=500, beta=3.0, x_sigma=0.01), rng(1))
    quiet = np.cumsum(rng(2).normal(0.0, 0.002, (500, 2)), axis=0)
    df = pd.DataFrame({"y": p.y, "x": p.x, "q1": quiet[:, 0], "q2": quiet[:, 1]})
    assert ssd(df).index[0] == ("q1", "q2")
    assert eg_screen(df).iloc[0][["a", "b"]].tolist() == ["y", "x"]


# ---------------------------------------------------------------- Engle-Granger


def test_engle_granger_matches_the_existing_wrapper() -> None:
    p = simulate_pair(PairSpec(n=800, beta=1.5), rng(3))
    new = engle_granger(p.y, p.x)
    old = mean_reversion.engle_granger(p.y, p.x)
    assert new.t_stat == pytest.approx(old["t_stat"])
    assert new.p_value == pytest.approx(old["p_value"])
    assert new.beta == pytest.approx(old["beta"])


def test_engle_granger_finds_the_true_pair() -> None:
    # one draw can miss by a few hundredths (static OLS has a finite-sample bias), so judge the
    # median over seeds
    spec = PairSpec(n=2000, beta=0.6, alpha=0.4)
    fits = [engle_granger(p.y, p.x) for p in (simulate_pair(spec, rng(s)) for s in range(40))]
    assert max(f.p_value for f in fits) < 0.01
    assert np.median([f.beta for f in fits]) == pytest.approx(0.6, abs=0.01)
    assert np.median([f.alpha for f in fits]) == pytest.approx(0.4, abs=0.02)


def test_false_positive_rates_single_and_both_orderings() -> None:
    # on unrelated walks one ordering rejects about 5%; keeping the better of two orderings
    # rejects more often, so it is not a 5% test
    single, both = [], []
    for s in range(600):
        w = walks(300, 2, 100 + s)
        single.append(engle_granger(w[:, 0], w[:, 1]).p_value < 0.05)
        both.append(engle_granger_both(w[:, 0], w[:, 1]) < 0.05)
    assert 0.03 < np.mean(single) < 0.075
    assert np.mean(both) > np.mean(single)
    assert np.all(np.array(both) >= np.array(single))


def test_eg_screen_lists_every_pair_once_sorted() -> None:
    df = pd.DataFrame(walks(200, 5, 7), columns=list("vwxyz"))
    out = eg_screen(df)
    assert len(out) == 10
    assert out["p_value"].is_monotonic_increasing
    assert not out.duplicated(["a", "b"]).any()


# ---------------------------------------------------------------- Johansen


# statsmodels casts complex eigenvalues to real inside coint_johansen; expected here
@pytest.mark.filterwarnings("ignore::numpy.exceptions.ComplexWarning")
def test_unrestricted_case_matches_statsmodels_exactly() -> None:
    w = walks(500, 3, 11)
    ours = johansen(w, constant="unrestricted")
    theirs = coint_johansen(w, det_order=0, k_ar_diff=1)
    assert np.allclose(ours.trace, theirs.lr1, rtol=1e-10)
    assert np.allclose(ours.critical, theirs.cvt)


def test_johansen_finds_one_relation_its_vector_and_constant() -> None:
    p = simulate_pair(PairSpec(n=2000, beta=1.5, alpha=0.3), rng(5))
    j = johansen(np.column_stack([p.y, p.x]))
    assert j.rank == 1
    assert j.vectors[:, 0] == pytest.approx([1.0, -1.5], abs=0.05)
    assert j.intercepts[0] == pytest.approx(-0.3, abs=0.05)


def test_johansen_three_series_with_one_relation() -> None:
    p = simulate_pair(PairSpec(n=2000, beta=0.8), rng(6))
    other = np.cumsum(rng(9).normal(0.0, 0.01, 2000))
    assert johansen(np.column_stack([p.y, p.x, other])).rank == 1


def test_restricted_constant_holds_its_size_where_unrestricted_does_not() -> None:
    # driftless walks: the restricted case rejects about 5%, the unrestricted about 12%
    restricted, unrestricted = [], []
    for s in range(600):
        w = walks(500, 2, 300 + s)
        restricted.append(johansen(w).rank > 0)
        unrestricted.append(johansen(w, constant="unrestricted").rank > 0)
    assert 0.03 < np.mean(restricted) < 0.075
    assert np.mean(unrestricted) > 0.09


def test_restricted_critical_values_match_a_simulation_of_the_null() -> None:
    # the 95% quantile of the rank-0 trace statistic for k independent walks, simulated,
    # against the table (finite samples run slightly above the asymptotic values)
    r = rng(12345)
    for k in (2, 3):
        stats = [johansen(np.cumsum(r.normal(size=(1000, k)), axis=0)).trace[0]
                 for _ in range(3000)]  # fmt: skip
        assert np.quantile(stats, 0.95) == pytest.approx(OL_RESTRICTED_TRACE[k][1], rel=0.06)


# ---------------------------------------------------------------- input checks


def test_inputs_are_checked() -> None:
    w = walks(100, 2, 0)
    with pytest.raises(EmptySeriesError):
        engle_granger(w[:10, 0], w[:10, 1])
    with pytest.raises(MissingValuesError):
        engle_granger(np.r_[w[:-1, 0], np.nan], w[:, 1])
    with pytest.raises(MisalignedDataError):
        engle_granger(w[:, 0], w[:-1, 1])
    with pytest.raises(InvalidParameterError):
        engle_granger(np.ones(100), w[:, 1])
    with pytest.raises(InvalidParameterError):
        engle_granger(w[:, 0], w[:, 1], lags=-1)
    with pytest.raises(MisalignedDataError):
        ssd(pd.DataFrame({"a": w[:, 0]}))
    with pytest.raises(MisalignedDataError):
        ssd(pd.DataFrame(w, columns=["a", "a"]))
    with pytest.raises(MisalignedDataError):
        johansen(w[:, 0])
    with pytest.raises(InvalidParameterError):
        johansen(w, level=0.02)
    with pytest.raises(InvalidParameterError):
        johansen(w, constant="trend")
    with pytest.raises(MisalignedDataError):
        johansen(walks(100, 5, 1))  # no restricted-constant table beyond four series
