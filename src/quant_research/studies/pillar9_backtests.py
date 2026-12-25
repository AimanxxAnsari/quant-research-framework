"""Pillar 9 step 9.2: size and power of the VaR and ES backtests on simulated GARCH-t data.

Every simulated market is a GARCH(1,1) with unit-variance t(6) shocks, so the true conditional
volatility of each day is known. The oracle forecast uses it with the true t quantiles; every
rejection of the oracle is a false one (size). The alternatives are wrong in known ways, and
the share of samples in which a test rejects them is its power:

    Normal, true volatility   right clustering, tails too thin
    Oracle x 0.8              right shape, risk 20% too low
    Constant volatility (t)   right unconditional tail, no clustering
    Historical simulation     the 250-day empirical quantile (slow to react)

Acerbi-Szekely Z2 needs the null distribution under each forecast's own predictive law: for
the location-scale forecasts it does not depend on the volatility path, so it is simulated
once per sample length; for historical simulation each day's law is its 250-day window, so
the null is drawn by resampling those windows. No model is fitted anywhere, so differences
come from the tests and not from estimation error.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from quant_research.risk import backtests as bt
from quant_research.risk.base import ES_LEVEL, VAR_LEVEL
from quant_research.risk.closed_form import normal_es, normal_var, t_es, t_var
from quant_research.vol.simulate import GarchSpec, simulate_garch

SPEC = GarchSpec(kind="garch", omega=2e-6, alpha=0.08, beta=0.90, nu=6.0)
HS_WINDOW = 250
LENGTHS = (250, 1000, 2500)
ALPHA = 0.05
SEED = 90_200
FORECASTS = (
    "Oracle (true GARCH-t)",
    "Normal, true volatility",
    "Oracle x 0.8",
    "Constant volatility (t)",
    "Historical simulation 250d",
)
TESTS = (
    "Kupiec",
    "Christoffersen independence",
    "Christoffersen conditional coverage",
    "Dynamic quantile",
    "Traffic light not green",
    "Acerbi-Szekely Z2",
)

Forecast = tuple[np.ndarray, np.ndarray, np.ndarray]  # var99, var975, es975


def hs_fast(r: np.ndarray, window: int = HS_WINDOW) -> Forecast:
    """Vectorised historical simulation, identical to ``HistoricalSimulation(window)``:
    forecasts for days ``window .. len(r) - 1``."""
    w = sliding_window_view(r, window)[:-1]  # window ending the day before each target
    v99 = -np.quantile(w, 1 - VAR_LEVEL, axis=1)
    v975 = -np.quantile(w, 1 - ES_LEVEL, axis=1)
    tail = w <= -v975[:, None]
    es = -(w * tail).sum(axis=1) / tail.sum(axis=1)
    return v99, v975, es


def market_forecasts(r: np.ndarray, s2: np.ndarray) -> dict[str, Forecast]:
    """The five forecasts for days HS_WINDOW .. end of a simulated path."""
    sig = np.sqrt(s2[HS_WINDOW:])
    nu = float(SPEC.nu or math.inf)
    t_mult = (t_var(VAR_LEVEL, nu), t_var(ES_LEVEL, nu), t_es(ES_LEVEL, nu))
    n_mult = (normal_var(VAR_LEVEL), normal_var(ES_LEVEL), normal_es(ES_LEVEL))
    const = math.sqrt(SPEC.unconditional_variance) * np.ones_like(sig)

    def scaled(s: np.ndarray, m: tuple[float, float, float]) -> Forecast:
        return s * m[0], s * m[1], s * m[2]

    return {
        FORECASTS[0]: scaled(sig, t_mult),
        FORECASTS[1]: scaled(sig, n_mult),
        FORECASTS[2]: scaled(0.8 * sig, t_mult),
        FORECASTS[3]: scaled(const, t_mult),
        FORECASTS[4]: hs_fast(r),
    }


def location_scale_null(
    draw: Callable[[np.random.Generator, tuple[int, int]], np.ndarray],
    mult: tuple[float, float],
    n: int,
    sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Z2 null for a forecast sigma_t * law: scale-free, so unit sigma is enough."""
    z = draw(rng, (sims, n))
    return bt.z2_null(z, np.full(n, mult[0]), np.full(n, mult[1]), ES_LEVEL)


def hs_null(r: np.ndarray, hs: Forecast, n: int, sims: int, rng: np.random.Generator) -> np.ndarray:
    """Z2 null for historical simulation: each day's draw comes from its own window."""
    w = sliding_window_view(r, HS_WINDOW)[:-1][-n:]
    idx = rng.integers(0, HS_WINDOW, size=(sims, n))
    draws = w[np.arange(n)[None, :], idx]
    return bt.z2_null(draws, hs[1][-n:], hs[2][-n:], ES_LEVEL)


def _rejections(ret: np.ndarray, f: Forecast, null: np.ndarray) -> dict[str, bool]:
    v99, v975, es = f
    h = bt.hits(ret, v99)
    z2 = bt.z2_stat(ret, v975, es, ES_LEVEL)
    return {
        TESTS[0]: bt.kupiec(h, VAR_LEVEL).p_value < ALPHA,
        TESTS[1]: bt.christoffersen_independence(h).p_value < ALPHA,
        TESTS[2]: bt.christoffersen_cc(h, VAR_LEVEL).p_value < ALPHA,
        TESTS[3]: bt.dq_test(ret, v99, VAR_LEVEL).p_value < ALPHA,
        TESTS[4]: bt.traffic_light(int(h.sum()), h.size, VAR_LEVEL) != "green",
        TESTS[5]: bt.z2_test(z2, null) < ALPHA,
    }


def _t_draw(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    nu = float(SPEC.nu or math.inf)
    return rng.standard_t(nu, shape) * math.sqrt((nu - 2.0) / nu)


def _n_draw(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    return rng.standard_normal(shape)


def size_power_study(
    reps: int = 1000, lengths: tuple[int, ...] = LENGTHS, null_sims: int = 4000, seed: int = SEED
) -> pd.DataFrame:
    """Rejection rate at 5% of every test for every forecast and sample length (long form)."""
    rng = np.random.default_rng(seed)
    nu = float(SPEC.nu or math.inf)
    rows = []
    for n in lengths:
        t_null = location_scale_null(
            _t_draw, (t_var(ES_LEVEL, nu), t_es(ES_LEVEL, nu)), n, null_sims, rng
        )
        n_null = location_scale_null(
            _n_draw, (normal_var(ES_LEVEL), normal_es(ES_LEVEL)), n, null_sims, rng
        )
        nulls = {FORECASTS[1]: n_null}
        counts = {(f, t): 0 for f in FORECASTS for t in TESTS}
        for _ in range(reps):
            r, s2 = simulate_garch(SPEC, n + HS_WINDOW, rng)
            ret = r[HS_WINDOW:]
            for name, fc in market_forecasts(r, s2).items():
                null = (
                    hs_null(r, fc, n, max(null_sims // 8, 200), rng)
                    if name == FORECASTS[4]
                    else nulls.get(name, t_null)
                )
                for test, rej in _rejections(ret, fc, null).items():
                    counts[(name, test)] += rej
        rows += [
            {"forecast": f, "test": t, "days": n, "reject": c / reps}
            for (f, t), c in counts.items()
        ]
    return pd.DataFrame(rows)


def _noisy(oracle: Forecast, rng: np.random.Generator, noise: float) -> Forecast:
    k = np.exp(noise * rng.standard_normal(oracle[0].size))
    return oracle[0] * k, oracle[1] * k, oracle[2] * k


def fz0_study(
    reps: int = 1000, lengths: tuple[int, ...] = (1000, 2500), seed: int = SEED + 1
) -> pd.DataFrame:
    """Diebold-Mariano on FZ0 losses. Size: two equally noisy oracles (independent 10% noise
    on the volatility), so every rejection is false. Power: oracle against each alternative;
    'right' counts rejections that favour the oracle, 'wrong' those that favour the other."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in lengths:
        tally: dict[str, list[int]] = {name: [0, 0] for name in FORECASTS[1:]}
        false = 0
        for _ in range(reps):
            r, s2 = simulate_garch(SPEC, n + HS_WINDOW, rng)
            ret = r[HS_WINDOW:]
            fc = market_forecasts(r, s2)
            o = fc[FORECASTS[0]]
            a, b = _noisy(o, rng, 0.1), _noisy(o, rng, 0.1)
            false += bt.fz0_compare(ret, a[1:], b[1:], ES_LEVEL).p_value < ALPHA
            for name in FORECASTS[1:]:
                res = bt.fz0_compare(ret, fc[name][1:], o[1:], ES_LEVEL)
                if res.p_value < ALPHA:
                    tally[name][0 if res.mean_diff > 0 else 1] += 1
        rows.append({"comparison": "Two equally noisy oracles (size)", "days": n,
                     "right": float("nan"), "wrong": false / reps})  # fmt: skip
        rows += [
            {"comparison": f"Oracle vs {k}", "days": n, "right": v[0] / reps, "wrong": v[1] / reps}
            for k, v in tally.items()
        ]
    return pd.DataFrame(rows)


def dq_simulated_size(
    reps: int = 1000,
    lengths: tuple[int, ...] = LENGTHS,
    sims: int = 1000,
    seed: int = SEED + 2,
) -> pd.DataFrame:
    """Rejection rate at 5% of the DQ test with chi-square and with simulated critical values
    (iid Bernoulli hits, realised VaR path as the regressor), for the oracle (size) and the
    other forecasts (power). Fewer null draws per sample than the registered 10,000 keep the
    run short; at a 5% cut-off 1,000 draws move the rate by well under a point."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in lengths:
        counts = {(f, k): 0 for f in FORECASTS for k in ("chi-square", "simulated")}
        for _ in range(reps):
            r, s2 = simulate_garch(SPEC, n + HS_WINDOW, rng)
            ret = r[HS_WINDOW:]
            for name, fc in market_forecasts(r, s2).items():
                counts[(name, "chi-square")] += bt.dq_test(ret, fc[0], VAR_LEVEL).p_value < ALPHA
                sim = bt.dq_test_simulated(ret, fc[0], VAR_LEVEL, rng, sims=sims)
                counts[(name, "simulated")] += sim.p_value < ALPHA
        rows += [
            {"forecast": f, "critical_values": k, "days": n, "reject": c / reps}
            for (f, k), c in counts.items()
        ]
    return pd.DataFrame(rows)
