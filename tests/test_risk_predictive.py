"""Predictive laws for the Z2 null, and the block laws behind GARCH forecasts (Pillar 9.5)."""

from __future__ import annotations

import numpy as np
import pytest

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.risk import backtests as bt
from quant_research.risk import predictive as pr
from quant_research.risk.closed_form import t_es, t_var
from quant_research.risk.measures import FilteredHistorical, GarchParametric
from quant_research.studies import pillar9_backtests as study
from quant_research.vol.simulate import simulate_garch


def test_one_block_matches_the_direct_location_scale_null() -> None:
    law = pr.StudentLaw(5.0)
    a = pr.z2_null_blocks([pr.LawBlock(0, 500, law)], 0.975, 400, np.random.default_rng(1))
    rng = np.random.default_rng(1)
    draws = np.vstack([law.sample(rng, (200, 500)), law.sample(rng, (200, 500))])
    b = bt.z2_null(draws, np.full(500, t_var(0.975, 5.0)), np.full(500, t_es(0.975, 5.0)), 0.975)
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_null_is_centred_near_zero_for_every_law() -> None:
    rng = np.random.default_rng(2)
    z = rng.standard_t(5, 5000) * np.sqrt(3 / 5)
    for law in (pr.NormalLaw(), pr.StudentLaw(6.0), pr.EmpiricalLaw(z), pr.EvtLaw(z)):
        null = pr.z2_null_blocks([pr.LawBlock(0, 2000, law)], 0.975, 400, rng)
        assert abs(float(np.mean(null))) < 0.03


def test_evt_law_keeps_the_tail_share_and_matches_its_es() -> None:
    rng = np.random.default_rng(3)
    z = rng.standard_t(4, 20_000) / np.sqrt(2)
    law = pr.EvtLaw(z)
    d = law.sample(rng, (1, 1_000_000))[0]
    share = law.tail.n_exceed / law.tail.n
    assert np.mean(-d > law.tail.threshold) == pytest.approx(share, abs=0.002)
    v, e = law.var_es(0.975)
    assert np.mean(-d[-d >= v]) == pytest.approx(e, rel=0.02)
    assert float(np.quantile(-d, 0.975)) == pytest.approx(v, rel=0.01)


def test_hs_null_matches_the_study_helper_draws() -> None:
    rng = np.random.default_rng(4)
    r = rng.standard_normal(800)
    hs = study.hs_fast(r)
    n = 300
    t = np.arange(r.size - n, r.size)
    null = pr.hs_z2_null(r, 250, t, hs[1][-n:], hs[2][-n:], 0.975, 4000, rng)
    ref = study.hs_null(r, hs, n, 4000, rng)
    # a 250-day window is a discrete law, so the null is not centred at 0; both versions
    # must agree on it
    assert null.shape == (4000,)
    assert float(np.mean(null)) == pytest.approx(float(np.mean(ref)), abs=0.02)
    assert float(np.std(null)) == pytest.approx(float(np.std(ref)), rel=0.05)


def test_laws_and_blocks_fail_loudly() -> None:
    with pytest.raises(InvalidParameterError):
        pr.StudentLaw(2.0)
    with pytest.raises(InvalidParameterError):
        pr.EmpiricalLaw(np.ones(10))
    law = pr.NormalLaw()
    with pytest.raises(MisalignedDataError):
        pr.z2_null_blocks([pr.LawBlock(1, 5, law)], 0.975, 100, np.random.default_rng(0))
    with pytest.raises(MisalignedDataError):
        pr.z2_null_blocks([pr.LawBlock(0, 5, law), pr.LawBlock(6, 9, law)], 0.975, 100,
                          np.random.default_rng(0))  # fmt: skip
    with pytest.raises(MisalignedDataError):
        pr.hs_z2_null(np.ones(300), 250, np.array([100]), np.ones(1), np.ones(1), 0.975, 100,
                      np.random.default_rng(0))  # fmt: skip


def test_block_laws_tile_the_forecast_and_rebuild_its_multiples() -> None:
    r, _ = simulate_garch(study.SPEC, 1400, np.random.default_rng(5))
    fc, laws = GarchParametric().forecast_with_laws(r, 1000)
    assert laws[0].lo == 0 and laws[-1].hi == fc.var99.size
    assert all(a.hi == b.lo for a, b in zip(laws[:-1], laws[1:], strict=True))
    np.testing.assert_allclose(fc.var99, GarchParametric().forecast(r, 1000).var99)
    # FHS rows divided by sigma give the empirical multiples of the block's residuals
    fhs, flaws = FilteredHistorical().forecast_with_laws(r, 1000)
    b = flaws[3]
    ratio = fhs.es975[b.lo : b.hi] / fhs.var975[b.lo : b.hi]
    v, e = pr.EmpiricalLaw(b.residuals).var_es(0.975)
    np.testing.assert_allclose(ratio, e / v, rtol=1e-10)


def test_h_day_sums_match_the_t_simulator_with_the_same_draws() -> None:
    import math

    from quant_research.risk.horizon import garch_h_day_sums, simulate_h_day
    from quant_research.vol.simulate import GarchSpec

    spec = GarchSpec(kind="gjr", omega=2e-6, alpha=0.05, gamma=0.06, beta=0.9, nu=6.0)
    a = simulate_h_day(spec, 4e-5, 10, 5000, np.random.default_rng(8))
    rng = np.random.default_rng(8)
    z = np.column_stack([rng.standard_t(6.0, 5000) * math.sqrt(4 / 6) for _ in range(10)])
    params = {"omega": 2e-6, "alpha": 0.05, "gamma": 0.06, "beta": 0.9}
    np.testing.assert_allclose(garch_h_day_sums(params, 4e-5, z), a, rtol=1e-12)
    with pytest.raises(InvalidParameterError):
        garch_h_day_sums({**params, "omega": 0.0}, 4e-5, z)
    with pytest.raises(InvalidParameterError):
        garch_h_day_sums(params, 4e-5, z[:, 0])
