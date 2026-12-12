"""Rolling out-of-sample forecasts: refit schedule, windows, no look-ahead, failed refits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.vol import Garch, RollingSpec, VolatilityEstimationError, rolling_forecasts
from quant_research.vol.base import FloatArray
from quant_research.vol.simulate import GarchSpec, simulate_garch


def series(n: int, seed: int = 0) -> pd.Series:
    r, _ = simulate_garch(GarchSpec(), n, np.random.default_rng(seed))
    return pd.Series(r, index=pd.bdate_range("2000-01-03", periods=n))


@dataclass
class Recorder:
    """A fake model that records what it was trained on and can fail on chosen refits."""

    fail_on: tuple[int, ...] = ()
    trained: list[tuple[int, float]] = field(default_factory=list)
    name: str = "fake"
    min_obs: int = 10

    def fit(self, returns: FloatArray) -> _FakeFit:
        call = len(self.trained)
        self.trained.append((returns.size, float(returns[-1])))
        if call in self.fail_on:
            raise VolatilityEstimationError("planned failure")
        return _FakeFit(call, float(np.mean(returns**2)))


@dataclass(frozen=True)
class _FakeFit:
    call: int
    level: float

    @property
    def params(self) -> Mapping[str, float]:
        return {"call": float(self.call)}

    def forecast(self, returns: FloatArray, start: int, horizons: Sequence[int]) -> FloatArray:
        n = returns.size - start
        return np.full((n, len(horizons)), self.level) * np.asarray(horizons, dtype=float)


def test_refits_happen_on_schedule_with_data_up_to_the_refit_day() -> None:
    r = series(300)
    rec = Recorder()
    out = rolling_forecasts(rec, r, RollingSpec(horizons=(1,), min_train=100, refit_every=50))
    assert [n for n, _ in rec.trained] == [100, 150, 200, 250, 300]
    # the last training return is the refit day's own return, never a later one
    assert [last for _, last in rec.trained] == [r.iloc[t] for t in (99, 149, 199, 249, 299)]
    assert list(out.refits.index) == list(r.index[[99, 149, 199, 249, 299]])
    assert out.variance.index[0] == r.index[99]
    assert len(out.variance) == 201
    assert out.failed_refits == 0


def test_a_rolling_window_trains_on_a_fixed_length() -> None:
    rec = Recorder()
    rolling_forecasts(rec, series(400), RollingSpec(horizons=(1,), min_train=100,
                                                    refit_every=60, window=150))  # fmt: skip
    assert [n for n, _ in rec.trained] == [100, 150, 150, 150, 150, 150]


def test_a_failed_refit_keeps_the_previous_parameters() -> None:
    rec = Recorder(fail_on=(1,))
    out = rolling_forecasts(rec, series(300), RollingSpec(horizons=(1,), min_train=100,
                                                          refit_every=50))  # fmt: skip
    assert out.failed_refits == 1
    assert out.refits["failed"].tolist() == [False, True, False, False, False]
    assert out.refits["call"].tolist() == [0.0, 0.0, 2.0, 3.0, 4.0]
    assert out.variance.notna().all().all()


def test_a_failed_first_refit_leaves_that_block_empty() -> None:
    rec = Recorder(fail_on=(0,))
    out = rolling_forecasts(rec, series(300), RollingSpec(horizons=(1,), min_train=100,
                                                          refit_every=50))  # fmt: skip
    v = out.variance[1]
    assert v.iloc[:50].isna().all() and v.iloc[50:].notna().all()


def test_rolling_forecasts_equal_a_direct_forecast_from_each_refit() -> None:
    r = series(1400, seed=1)
    spec = RollingSpec(min_train=1000, refit_every=100)
    out = rolling_forecasts(Garch("garch", "t"), r, spec)
    x = r.to_numpy()
    fit = Garch("garch", "t").fit(x[:1100])  # the refit at origin 1099
    direct = fit.forecast(x[:1199], 1099, spec.horizons)
    np.testing.assert_allclose(out.variance.iloc[100:200].to_numpy(), direct, rtol=1e-10)


def test_rolling_forecasts_ignore_data_after_the_sample_cut() -> None:
    r = series(1300, seed=2)
    spec = RollingSpec(min_train=1000, refit_every=42)
    full = rolling_forecasts(Garch("gjr", "t"), r, spec).variance
    cut = rolling_forecasts(Garch("gjr", "t"), r.iloc[:1150], spec).variance
    pd.testing.assert_frame_equal(full.loc[cut.index], cut, rtol=1e-12)


def test_rolling_inputs_are_checked() -> None:
    r = series(300)
    with pytest.raises(MisalignedDataError):
        rolling_forecasts(Recorder(), r.reset_index(drop=True))
    with pytest.raises(MisalignedDataError):
        rolling_forecasts(Recorder(), r.iloc[::-1])
    with pytest.raises(InvalidParameterError):
        RollingSpec(min_train=500, window=100)
    with pytest.raises(InvalidParameterError):
        RollingSpec(refit_every=0)
