"""Per-half-year signal builders: shapes, timing, no look-ahead, stop twins, curve signs."""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError
from quant_research.pairs.halfyear import curve_half_year, fx_half_year, fx_weights
from quant_research.pairs.simulate import CurveSpec, PairSpec, simulate_curve, simulate_pair

N_FORM, N_TRADE = 400, 126
FX_TRIALS = {"distance", "sscore static 1.25", "sscore static 2", "sscore kalman 1.25",
             "sscore kalman 2", "copula 0.05", "copula 0.1"}  # fmt: skip


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray]:
    p = simulate_pair(PairSpec(n=N_FORM + N_TRADE, beta=1.2, half_life=5.0),
                      np.random.default_rng(11))  # fmt: skip
    return p.y, p.x


@pytest.fixture(scope="module")
def curve() -> np.ndarray:
    spec = CurveSpec(n_days=N_FORM + N_TRADE)  # tenors 2, 3, 5, 7, 10, 20, 30
    return simulate_curve(spec, np.random.default_rng(12)).yields[:, [0, 2, 4]] / 100.0


def test_fx_gives_all_seven_trials_flat_at_the_end(pair) -> None:
    sig = fx_half_year(*pair, N_FORM)
    assert set(sig) == FX_TRIALS
    for s in sig.values():
        assert s.plain.shape == s.stopped.shape == s.beta.shape == (N_TRADE,)
        assert set(np.unique(s.plain)) <= {-1.0, 0.0, 1.0}
        assert (s.plain[-2:] == 0).all() and (s.stopped[-2:] == 0).all()


def test_mean_reverting_pair_trades(pair) -> None:
    sig = fx_half_year(*pair, N_FORM)
    assert np.abs(sig["sscore static 1.25"].plain).sum() > 0
    assert np.abs(sig["distance"].plain).sum() > 0


def test_stop_twin_only_ever_goes_flat(pair) -> None:
    for s in fx_half_year(*pair, N_FORM).values():
        differ = s.plain != s.stopped
        assert (s.stopped[differ] == 0).all()


def test_fx_signals_have_no_look_ahead(pair) -> None:
    y, x = pair
    full = fx_half_year(y, x, N_FORM)
    cut = fx_half_year(y[: N_FORM + 80], x[: N_FORM + 80], N_FORM)
    for k in full:
        # the truncated run is forced flat on its own last two days, so compare before them
        assert np.array_equal(full[k].plain[:78], cut[k].plain[:78]), k
        assert np.allclose(full[k].beta[:80], cut[k].beta)


def test_curve_trials_and_weights(curve) -> None:
    hy = curve_half_year(curve, [2.0, 5.0, 10.0], N_FORM)
    assert set(hy.signals) == {"distance", "sscore 1.25", "sscore 2"}
    assert np.abs(hy.bond_weights).sum() == pytest.approx(1.0)
    assert hy.bond_weights[1] > 0 > hy.bond_weights[0]
    assert np.allclose(hy.bond_weights * hy.durations / (hy.bond_weights[1] * hy.durations[1]),
                       hy.yield_weights)  # fmt: skip


def test_curve_goes_long_the_belly_when_the_butterfly_yield_is_high(curve) -> None:
    hy = curve_half_year(curve, [2.0, 5.0, 10.0], N_FORM)
    b = curve @ hy.yield_weights
    m, sd = b[:N_FORM].mean(), b[:N_FORM].std(ddof=1)
    pos = hy.signals["distance"].plain
    opened = np.flatnonzero(np.diff(np.concatenate([[0.0], pos])) != 0)
    assert (pos[opened] != 0).any()  # the sample must contain at least one trade
    for t in opened:
        if pos[t] != 0:
            assert np.sign(pos[t]) == np.sign(b[N_FORM + t] - m)
            assert abs(b[N_FORM + t] - m) > 2 * sd


def test_fx_weights_scale_to_gross_one() -> None:
    wy, wx = fx_weights([1.0, -1.0, 0.0], [0.5, 2.0, 1.0])
    assert np.allclose(np.abs(wy) + np.abs(wx), [1.0, 1.0, 0.0])
    assert wy[0] > 0 > wx[0] and wy[1] < 0 < wx[1]


def test_short_formation_is_rejected(pair) -> None:
    with pytest.raises(InvalidParameterError):
        fx_half_year(pair[0][:200], pair[1][:200], 50)
