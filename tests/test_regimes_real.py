"""Pillar 13 real-data study plumbing, tested without the warehouse."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_research.data.settings import Settings
from quant_research.errors import ConfigError
from quant_research.regimes import EMConfig, RefitSpec, realtime_probabilities
from quant_research.studies import pillar13_holdout as hold
from quant_research.studies import pillar13_real as real
from quant_research.studies import pillar13_real_data as d
from quant_research.studies import pillar13_real_run as run
from quant_research.validation.synthetic import regime_switching


def _settings(root: Path) -> Settings:
    return Settings(root=root, data_dir=root / "data", config_dir=root / "config")


def test_returns_stop_before_the_holdout(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = pd.bdate_range("2023-01-02", "2028-03-31")
    fake = pd.Series(0.001, index=idx)
    monkeypatch.setattr(d.p11, "forecast_returns", lambda settings, label: fake)
    r = d.returns(None, "GBP")  # type: ignore[arg-type]
    assert r.index.max() < d.HOLDOUT_START
    assert d.returns(None, "GBP", end=None).index.max() == idx[-1]  # type: ignore[arg-type]


def test_period_split_is_on_the_day_the_return_is_earned() -> None:
    closes = pd.DatetimeIndex(["2027-11-26", "2027-11-29", "2027-11-30", "2027-12-01"])
    earned = run.next_dates(closes)
    assert list(earned.iloc[:3]) == list(closes[1:])
    full, holdout = run.in_period(earned, "full"), run.in_period(earned, "holdout")
    # the weight set at the close of 30 November earns 1 December: a holdout return
    assert list(full) == [True, True, False, False]
    assert list(holdout) == [False, False, True, True]


def test_regime_variance_is_the_expected_squared_return() -> None:
    x, _ = regime_switching(700, np.random.default_rng(1))
    rt = realtime_probabilities(pd.Series(x), RefitSpec(300, 100, em=EMConfig(n_starts=0)))
    v = run.regime_variance(rt, rt.next_day.index, 2)
    par = rt.refits.iloc[0]
    p = rt.next_day.iloc[0].to_numpy()
    m2 = np.array([par["sigma0"] ** 2 + par["mu0"] ** 2, par["sigma1"] ** 2 + par["mu1"] ** 2])
    assert v.iloc[0] == pytest.approx(float(p @ m2))
    assert (v > 0).all()


def test_weights_follow_the_registered_rules() -> None:
    sig = pd.DataFrame({"garch_t": [1e-4, 4e-4], "ewma": [1e-4, 1e-4],
                        "threshold_turbulent": [0.0, 1.0], "regime_var_2": [1e-4, 1e-6],
                        "p_turbulent_2": [0.2, 0.7]})  # fmt: skip
    w = run.weights(sig, 0.16, 2)
    assert list(w["binary regime"]) == [1.0, 0.0]
    assert list(w["binary threshold"]) == [1.0, 0.0]
    assert w["regime targeting"][1] == d.CAP  # a tiny forecast hits the leverage cap
    assert w["GARCH-t targeting"][0] == pytest.approx(0.16 / np.sqrt(252e-4))


def test_holm_family_has_exactly_32_tests() -> None:
    rows = [{"series": s, "test": t, "confirmatory": True, "p_value": 0.01 * (i + 1)}
            for i, (s, t) in enumerate((s, t) for s in d.SERIES for t in ("H1", "H2"))]  # fmt: skip
    tests = pd.DataFrame(rows + [{"series": "GBP", "test": "X3-H1", "confirmatory": False,
                                  "p_value": 0.001}])  # fmt: skip
    out = real.with_holm(tests)
    assert out["p_holm"].notna().sum() == 32
    assert np.isnan(out.loc[out["test"] == "X3-H1", "p_holm"]).all()
    with pytest.raises(ConfigError):
        real.with_holm(tests.iloc[1:])


def test_freezing_the_holdout_happens_once(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    sample = pd.DataFrame({"last_day": ["2026-12-01", "2026-12-04"]})
    path = real.freeze_holdout(s, {"git_commit": "abc1234"}, sample)
    first = json.loads(path.read_text())
    assert first["opens_not_before"] == "2029-12-01" and first["returns_from"] == "2027-12-01"
    real.freeze_holdout(s, {"git_commit": "fffffff"}, sample)
    assert json.loads(path.read_text())["frozen_at_commit"] == "abc1234"


def test_holdout_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(tmp_path)
    monkeypatch.setattr(d, "guard", lambda settings: None)
    with pytest.raises(ConfigError, match="no frozen holdout"):
        hold.guard(s, today=date(2030, 1, 1))
    real.freeze_holdout(s, {"git_commit": "abc1234"}, pd.DataFrame({"last_day": ["2026-12-04"]}))
    with pytest.raises(ConfigError, match="opens on 2029-12-01"):
        hold.guard(s, today=date(2029, 11, 30))
    assert hold.guard(s, today=date(2029, 12, 1)) == real.holdout_dir(s)
    (real.holdout_dir(s) / hold.OPENED).write_text("x")
    with pytest.raises(ConfigError, match="opens once"):
        hold.guard(s, today=date(2030, 6, 1))


def test_real_run_refuses_without_the_tag(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not tagged"):
        d.guard(_settings(tmp_path), tag="no-such-tag-anywhere")


def test_holdout_report_compares_signs() -> None:
    base = {"part": "all", "ci_low": -0.1, "ci_high": 0.1, "n_days": 500}
    hol = pd.DataFrame([{**base, "series": "GBP", "test": "H1", "diff": 0.05},
                        {**base, "series": "GBP", "test": "H2", "diff": -0.02}])  # fmt: skip
    full = pd.DataFrame([{**base, "series": "GBP", "test": "H1", "diff": 0.01},
                         {**base, "series": "GBP", "test": "H2", "diff": 0.03}])  # fmt: skip
    rep = hold.same_sign(hol, full)
    assert list(rep["same_sign"]) == [True, False]


def test_events_are_the_registered_list() -> None:
    assert len(d.EVENTS) == 10
    assert all(pd.Timestamp(a) <= pd.Timestamp(b) for _, a, b in d.EVENTS)


def test_series_job_end_to_end_on_synthetic_data(monkeypatch: pytest.MonkeyPatch) -> None:
    # the whole per-series pipeline on simulated returns, with the warehouse loaders replaced
    x, _ = regime_switching(1400, np.random.default_rng(3))
    idx = pd.bdate_range("2010-01-04", periods=x.size)  # clear of the 30Y window
    r = pd.Series(x, index=idx, name="UST30Y")
    nxt = pd.Series(np.expm1(x), index=idx).shift(-1).iloc[:-1]
    td = d.p11.TargetingData(nxt.rename("next_excess"), pd.Series(1e-4, index=nxt.index))
    monkeypatch.setattr(run, "load_settings", lambda: None)
    monkeypatch.setattr(d, "returns", lambda settings, label, end=None: r)
    monkeypatch.setattr(d.p11, "targeting_data", lambda settings, label: td)
    monkeypatch.setattr(d, "MIN_TRAIN", 500)
    monkeypatch.setattr(d, "REFIT_EVERY", 200)
    out = run.series_job(("UST30Y", "full", "abcdef0"))
    t = out["tests"]
    assert set(t["test"]) == {"H1", "H2", "X3-H1", "X3-H2", "X-EWMA"}
    assert t["confirmatory"].sum() == 2  # H1 and H2 on the whole period only
    m = out["metrics"]
    assert len(m) == (len(run.RULES) + len(run.REGIME_RULES)) * len(d.COST_MULTIPLIERS)
    assert {"change_points", "smoothed_monthly", "full_sample_fit"} <= out.keys()
    f = out["forecasts_UST30Y"]
    assert list(f.columns) == ["refit_date", "p_state0", "p_state1", "commit"]
    assert np.allclose(f[["p_state0", "p_state1"]].sum(axis=1), 1.0, atol=2e-6)


def test_report_is_fully_generated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quant_research.studies import pillar13_real_report as rep

    x, _ = regime_switching(1400, np.random.default_rng(4))
    idx = pd.bdate_range("2010-01-04", periods=x.size)
    r = pd.Series(x, index=idx)
    nxt = pd.Series(np.expm1(x), index=idx).shift(-1).iloc[:-1]
    td = d.p11.TargetingData(nxt.rename("next_excess"), pd.Series(1e-4, index=nxt.index))
    monkeypatch.setattr(run, "load_settings", lambda: None)
    monkeypatch.setattr(d, "returns", lambda settings, label, end=None: r)
    monkeypatch.setattr(d.p11, "targeting_data", lambda settings, label: td)
    monkeypatch.setattr(d, "MIN_TRAIN", 500)
    monkeypatch.setattr(d, "REFIT_EVERY", 400)
    one = run.series_job(("GBP", "full", "abcdef0"))
    folder = tmp_path / "reports" / "pillar13" / "real"
    folder.mkdir(parents=True)
    for key, df in one.items():
        if key.startswith("forecasts_"):
            continue
        # the same synthetic result for every registered series
        pd.concat([df.assign(series=lab) for lab in d.SERIES]).to_csv(folder / f"{key}.csv",
                                                                       index=False)  # fmt: skip
    tests = pd.read_csv(folder / "tests.csv")
    # one flat rule: GBP's H2 cannot be computed on the whole period
    flat = (tests["series"] == "GBP") & (tests["test"] == "H2") & (tests["part"] == "all")
    tests.loc[flat, ["diff", "p_value", "ci_low", "ci_high"]] = float("nan")
    tests["reason"] = tests["reason"].astype(object)  # all empty, so read back as floats
    tests.loc[flat, "computable"] = False
    tests.loc[flat, "reason"] = "binary regime returns have no variance"
    real.with_holm(tests).to_csv(folder / "tests.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps({"git_commit": "abcdef0123"}))
    text = rep.block(folder)
    assert "nan" not in text.lower()
    assert not any("{" in line or "}" in line for line in text.splitlines())
    assert text.count("<picture>") == 2
    assert "not computable" in text and "binary regime returns have no variance" in text
    assert (tmp_path / rep.FIG_TESTS).exists() and (tmp_path / rep.FIG_MAP).exists()


def test_flat_rule_is_not_computable_and_counts_as_p_one() -> None:
    rng = np.random.default_rng(7)
    live = rng.normal(0.0, 0.01, 400)
    out = run.compare(np.zeros(400), live, "binary regime", "binary threshold")
    assert out["computable"] is False
    assert out["reason"] == "binary regime returns have no variance"
    assert all(np.isnan(out[c]) for c in ("diff", "p_value", "ci_low", "ci_high"))
    both = run.compare(np.zeros(400), np.zeros(400), "binary regime", "binary threshold")
    assert both["reason"] == "binary regime and binary threshold returns have no variance"
    ok = run.compare(live, rng.normal(0.0, 0.01, 400), "a", "b")
    assert ok["computable"] is True and 0.0 <= ok["p_value"] <= 1.0
    # in the Holm family a not-computable test is p = 1, and the others are unchanged
    rows = [{"series": s, "test": t, "confirmatory": True, "p_value": 0.001}
            for s in d.SERIES for t in ("H1", "H2")]  # fmt: skip
    rows[0]["p_value"] = float("nan")
    adj = real.with_holm(pd.DataFrame(rows))["p_holm"].to_numpy()
    assert adj[0] == 1.0
    assert np.allclose(adj[1:], 0.001 * 32)  # tied p-values all take the first step's 32x


def test_resample_without_variance_is_not_computable() -> None:
    # invested on two days only: some stationary-bootstrap resamples miss both
    a = np.zeros(300)
    a[[10, 200]] = [0.01, -0.02]
    out = run.compare(a, np.random.default_rng(8).normal(0, 0.01, 300), "binary regime", "b")
    assert out["computable"] is False
    assert out["reason"] == "a bootstrap resample had no variance"


def test_metrics_of_a_flat_rule_are_nan_not_an_error() -> None:
    m = run.safe_metrics(np.zeros(500))
    assert np.isnan(m["sharpe"]) and m["ann_vol"] == 0.0
    assert set(m) == set(run.safe_metrics(np.random.default_rng(9).normal(0, 0.01, 500)))


def test_holdout_report_leaves_sign_empty_when_not_computable() -> None:
    base = {"part": "all", "ci_low": float("nan"), "ci_high": float("nan"), "n_days": 500}
    hol = pd.DataFrame([{**base, "series": "GBP", "test": "H2", "diff": float("nan")}])
    full = pd.DataFrame([{**base, "series": "GBP", "test": "H2", "diff": 0.03}])
    assert hold.same_sign(hol, full)["same_sign"].isna().all()


def test_metrics_record_a_measure_the_series_cannot_have() -> None:
    # invested on one day only: scaled to 10% volatility that day is below -100%
    a = np.zeros(30000)
    a[100] = -0.02
    m = run.safe_metrics(a)
    assert np.isnan(m["max_dd_matched"]) and m["note"]
    assert np.isfinite(m["sharpe"])


def test_three_state_rows_use_three_state_weights() -> None:
    # the first real run took the three-state rules' weights from the two-state model
    n = 300  # vol of vol needs at least two 63-day windows
    runs: dict[tuple[int, str, float], np.ndarray] = {}
    for k in d.STATES:
        for rule in run.RULES:
            if k != d.HEADLINE_STATES and rule not in run.REGIME_RULES:
                continue
            w = np.full(n, 1.0 if k == 2 else 0.5)
            for mult in d.COST_MULTIPLIERS:
                runs[(k, rule, mult)] = np.random.default_rng(k).normal(0, 0.01, n)
                runs[(k, rule + " weights", mult)] = w
                runs[(k, rule + " turnover", mult)] = np.zeros(n)
    m = pd.DataFrame(run.metric_rows("GBP", runs))
    lev = m[(m["cost_mult"] == 1.0) & (m["rule"] == "binary regime")].set_index("states")
    assert lev.loc[2, "avg_leverage"] == 1.0 and lev.loc[3, "avg_leverage"] == 0.5
