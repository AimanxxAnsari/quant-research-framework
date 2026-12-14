"""Pillar 6 real-data plumbing on synthetic markets: calendar, segments, runners, screen."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_research.backtest.market import Market
from quant_research.pairs.simulate import CurveSpec, PairSpec, simulate_curve, simulate_pair
from quant_research.studies import pillar6_real_data as D
from quant_research.studies import pillar6_real_run as R

N = D.N_FORM + 300


def _dates(n: int, start: str = "2001-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _pair(seed: int = 0, n: int = N) -> D.PairData:
    p = simulate_pair(PairSpec(n=n, beta=0.9, half_life=4.0), np.random.default_rng(seed))
    idx = _dates(n)
    close = pd.DataFrame({"AUD": np.exp(p.y), "NZD": np.exp(p.x)}, index=idx)
    m = Market(open=close.copy(), close=close, asset_class={"AUD": "fx", "NZD": "fx"},
               asset_rate=pd.DataFrame(2.0, index=idx, columns=close.columns),
               asset_day_count={"AUD": 365, "NZD": 365},
               cash_rate=pd.Series(1.0, index=idx))  # fmt: skip
    return D.PairData("AUD", "NZD", m, np.ones(n, dtype=bool))


def _fly(seed: int = 1) -> D.FlyData:
    yl = simulate_curve(CurveSpec(n_days=N), np.random.default_rng(seed)).yields[:, [0, 2, 4]]
    idx = _dates(N)
    cols = [D.INDEX_ID[t] for t in (2, 5, 10)]
    prices = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.002, (N, 3)), axis=0))
    close = pd.DataFrame(prices, index=idx, columns=cols)
    m = Market(open=close.copy(), close=close, asset_class=dict.fromkeys(cols, "etf"),
               asset_rate=pd.DataFrame(0.0, index=idx, columns=cols),
               asset_day_count=dict.fromkeys(cols, 360),
               cash_rate=pd.Series(1.0, index=idx))  # fmt: skip
    ylds = pd.DataFrame(yl / 100.0, index=idx, columns=["a", "b", "c"])
    return D.FlyData((2, 5, 10), m, ylds, np.ones(N, dtype=bool))


# ---------------------------------------------------------------- calendar


def test_half_years_need_full_formation_and_stop_at_end() -> None:
    idx = _dates(N)
    ws = D.half_years(idx, np.ones(N, dtype=bool), None, "2099-12-31")
    assert ws, "expected at least one window"
    for w in ws:
        assert w.first >= D.N_FORM
        assert idx[w.first].month in (1, 7) and idx[w.first].day <= 7
    cut = D.half_years(idx, np.ones(N, dtype=bool), None, str(idx[ws[0].last].date()))
    assert [w.label for w in cut] == [ws[0].label]


def test_half_years_skip_incomplete_and_blocked_windows() -> None:
    idx = _dates(N)
    ok = np.ones(N, dtype=bool)
    ws = D.half_years(idx, ok, None, "2099-12-31")
    ok[ws[0].form_start + 5] = False
    assert ws[0].label not in [w.label for w in D.half_years(idx, ok, None, "2099-12-31")]
    blocked = (idx[ws[0].first], idx[ws[0].first])
    labels = [w.label for w in D.half_years(idx, np.ones(N, bool), None, "2099-12-31", blocked)]
    assert ws[0].label not in labels


def test_pair_calendar_keeps_only_days_with_both_fixings() -> None:
    def one(ccy: str, idx: pd.DatetimeIndex, rate: float) -> Market:
        c = pd.DataFrame({ccy: np.linspace(1.0, 1.1, len(idx))}, index=idx)
        return Market(open=c.copy(), close=c, asset_class={ccy: "fx"},
                      asset_rate=pd.DataFrame(rate, index=idx, columns=[ccy]),
                      asset_day_count={ccy: 365}, cash_rate=pd.Series(1.0, index=idx),
                      high_prices=c.copy(), low_prices=c.copy())  # fmt: skip

    idx = _dates(10)
    a, b = one("AUD", idx, 3.0), one("NZD", idx.delete(4), 2.0)  # NZD misses one day
    m = D.combine_pair(a, b)
    assert len(m.dates) == 9 and idx[4] not in m.dates
    assert m.assets == ["AUD", "NZD"] and m.close.notna().all().all()
    assert m.asset_day_count == {"AUD": 365, "NZD": 365}


def test_screen_universe_is_36_pairs_in_registered_order() -> None:
    assert len(D.SCREEN) == 36
    assert ("EUR", "GBP") in D.SCREEN and ("GBP", "EUR") not in D.SCREEN
    assert set(D.SHORT_LIST) <= set(D.SCREEN)


# ---------------------------------------------------------------- runners


def test_pair_window_runs_every_trial_and_engines_agree() -> None:
    pdat = _pair()
    w = D.half_years(pdat.market.dates, pdat.valid, None, "2099-12-31")[0]
    col = R.Collector()
    ids = [f"fx-short|AUD/NZD|sscore static 1.25|{v}" for v in R.VARIANTS]
    out = R.pair_window(pdat, w, "fx-short", col, check=ids)
    assert len(out) == 7 and all(set(v) == set(R.VARIANTS) for v in out.values())
    one = col.frames(1.0)
    assert one.shape[1] == 14
    assert one.index[0] == pdat.market.dates[w.first]
    assert one.index[-1] == pdat.market.dates[w.last]
    assert max(col.gaps.values()) < 1e-10


def test_flat_days_earn_exactly_cash_and_costs_only_hurt() -> None:
    pdat = _pair(3)
    w = D.half_years(pdat.market.dates, pdat.valid, None, "2099-12-31")[0]
    col = R.Collector()
    R.pair_window(pdat, w, "fx-short", col)
    free, one, three = (col.frames(m) for m in (0.0, 1.0, 3.0))
    assert np.allclose(free.iloc[:2], 0.0, atol=1e-15)  # nothing is held on the first two days
    traded = col.activity["fx-short|AUD/NZD|distance|plain"]["round trips"] > 0
    tid = "fx-short|AUD/NZD|sscore static 1.25|plain"
    assert three[tid].sum() <= one[tid].sum() <= free[tid].sum()
    assert traded or col.activity[tid]["round trips"] > 0


def test_fly_window_uses_duration_costs_and_agrees_across_engines() -> None:
    fd = _fly()
    w = D.half_years(fd.market.dates, fd.valid, None, "2099-12-31")[0]
    col = R.Collector()
    out = R.fly_window(fd, w, col, check=["curve|2-5-10|sscore 1.25|plain"])
    assert set(out) == {"distance", "sscore 1.25", "sscore 2"}
    costs = col.windows[0]
    assert costs["cost 2y bp"] < costs["cost 5y bp"] < costs["cost 10y bp"]
    assert max(col.gaps.values()) < 1e-10


def test_screen_selects_the_cointegrated_pair_only() -> None:
    good = _pair(4)
    rng = np.random.default_rng(9)
    idx = good.market.dates
    walk = pd.DataFrame({"NOK": np.exp(np.cumsum(rng.normal(0, 0.01, N))),
                         "SEK": np.exp(np.cumsum(rng.normal(0, 0.01, N)))}, index=idx)  # fmt: skip
    bad_m = Market(open=walk.copy(), close=walk, asset_class={"NOK": "fx", "SEK": "fx"},
                   asset_rate=pd.DataFrame(0.0, index=idx, columns=walk.columns),
                   asset_day_count={"NOK": 360, "SEK": 360},
                   cash_rate=pd.Series(0.0, index=idx))  # fmt: skip
    bad = D.PairData("NOK", "SEK", bad_m, np.ones(N, dtype=bool))
    pairs = {"AUD/NZD": good, "NOK/SEK": bad}
    windows = {n: {w.label: w for w in D.half_years(p.market.dates, p.valid, None, "2099-12-31")}
               for n, p in pairs.items()}  # fmt: skip
    label = next(iter(windows["AUD/NZD"]))
    assert R.screen_select(pairs, label, windows) == ["AUD/NZD"]


def test_descriptives_report_the_formation_tests() -> None:
    pdat = _pair(5)
    w = D.half_years(pdat.market.dates, pdat.valid, None, "2099-12-31")[0]
    row = R.pair_descriptives(pdat, w)
    assert row["eg_p"] < 0.05 and row["johansen_rank"] >= 1
    assert 0 < float(row["half_life"]) < 30  # type: ignore[arg-type]


@pytest.mark.parametrize("pos,expected_days", [([0, 1, 1, 0, 0], 2)])
def test_activity_counts_follow_fill_timing(pos, expected_days) -> None:
    col = R.Collector()
    p = np.array(pos, dtype=float)
    r = pd.Series([0.0, 0.0, 0.01, 0.02, 0.0])
    col.count("t", p, r, p)
    a = col.activity["t"]
    assert a["days in position"] == expected_days
    assert a["round trips"] == 1 and a["winning trips"] == 1
