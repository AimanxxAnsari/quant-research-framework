"""Pillar 12 step 12.2: what the scores can and cannot tell apart, on simulated forecasts.

Pure simulation with fixed seeds. Three questions the ledger will face:

1. Yes/no calls: do Brier, its CORP parts and the log score rank a calibrated forecaster above
   overconfident, underconfident and biased ones, and how many calls does it take before
   miscalibration is flagged (the MCB resampling test at 5%)?
2. Density forecasts of daily returns from a GARCH market: does the PIT and the Berkowitz test
   catch variance that is too small, too large or held constant?
3. Tail forecasts (VaR and ES at 2.5%): do pinball and FZ0 prefer the true values?
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from quant_research.forecast import calibration as cal
from quant_research.forecast import scores
from quant_research.forecast.pit import berkowitz_z, pit_normal, z_normal

SEED = 20261225

# ---------------------------------------------------------------- yes/no calls

CALLERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "calibrated": lambda p: p,
    "overconfident": lambda p: expit(2.0 * logit(p)),
    "underconfident": lambda p: expit(0.5 * logit(p)),
    "biased up": lambda p: expit(logit(p) + 0.75),
    "climatology": lambda p: np.full_like(p, 0.5),
}
CALL_COUNTS = (26, 52, 104, 208, 520)  # half a year to ten years of weekly calls


def simulate_calls(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """True event probabilities from Beta(2, 2) (mean 0.5) and the outcomes they produce."""
    truth = np.clip(rng.beta(2.0, 2.0, n), 0.01, 0.99)
    return truth, (rng.random(n) < truth).astype(np.float64)


def calls_table(n: int = 1_000, n_sim: int = 499) -> pd.DataFrame:
    """Brier, its CORP parts, log score and the calibration test p-value, one row per caller."""
    rng = np.random.default_rng(SEED)
    truth, y = simulate_calls(n, rng)
    rows = []
    for name, f in CALLERS.items():
        p = f(truth)
        d = cal.decompose(p, y)
        rows.append({"forecaster": name, "Brier": d.score, "MCB": d.mcb, "DSC": d.dsc,
                     "UNC": d.unc, "log score": scores.log_score_binary(p, y).mean(),
                     "calibration test p": cal.mcb_test(p, y, rng, n_sim)})  # fmt: skip
    return pd.DataFrame(rows).set_index("forecaster")


def reliability_curves(n: int = 1_000) -> pd.DataFrame:
    """CORP reliability curves (long format) on the same sample as ``calls_table``."""
    rng = np.random.default_rng(SEED)
    truth, y = simulate_calls(n, rng)
    parts = []
    for name, f in CALLERS.items():
        rel = cal.reliability(f(truth), y)
        parts.append(pd.DataFrame({"forecaster": name, "forecast": rel.forecast,
                                   "observed": rel.observed, "count": rel.count}))  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def detection_power(reps: int = 200, n_sim: int = 99) -> pd.DataFrame:
    """Share of samples where the 5% calibration test flags each caller, by number of calls.

    For the calibrated caller (and climatology, which is also calibrated) this is the test's
    size and should be near 5%.
    """
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for n in CALL_COUNTS:
        flagged = dict.fromkeys(CALLERS, 0)
        for _ in range(reps):
            truth, y = simulate_calls(n, rng)
            for name, f in CALLERS.items():
                flagged[name] += cal.mcb_test(f(truth), y, rng, n_sim) < 0.05
        rows += [{"calls": n, "forecaster": k, "flagged": v / reps} for k, v in flagged.items()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- daily returns

DENSITIES: dict[str, float | None] = {
    "true GARCH variance": 1.0,
    "too narrow (sd x 0.8)": 0.8,
    "too wide (sd x 1.25)": 1.25,
    "constant variance": None,
}
DAILY_SD = 0.006  # 0.6% a day, roughly a major currency against the dollar
ALPHA_G, BETA_G = 0.06, 0.92
DAY_COUNTS = (250, 500, 1_000, 2_500)
TAIL = 0.025


def simulate_garch(n: int, rng: np.random.Generator, burn: int = 500) -> tuple[np.ndarray, ...]:
    """Daily returns from GARCH(1,1) with normal shocks; returns (returns, true sd)."""
    omega = DAILY_SD**2 * (1 - ALPHA_G - BETA_G)
    z = rng.standard_normal(n + burn)
    var = np.empty(n + burn)
    r = np.empty(n + burn)
    var[0] = DAILY_SD**2
    for t in range(n + burn):
        if t > 0:
            var[t] = omega + ALPHA_G * r[t - 1] ** 2 + BETA_G * var[t - 1]
        r[t] = np.sqrt(var[t]) * z[t]
    return r[burn:], np.sqrt(var[burn:])


def _forecast_sd(name: str, sd: np.ndarray) -> np.ndarray:
    mult = DENSITIES[name]
    return np.full_like(sd, DAILY_SD) if mult is None else mult * sd


def density_table(n: int = 2_500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Log score and Berkowitz test on one ten-year sample, and the PIT values (long format)."""
    r, sd = simulate_garch(n, np.random.default_rng(SEED + 2))
    rows, pits = [], []
    for name in DENSITIES:
        s = _forecast_sd(name, sd)
        u = pit_normal(r, 0.0, s)
        b = berkowitz_z(z_normal(r, 0.0, s))
        rows.append({"forecast": name, "log score": scores.log_score_normal(r, 0.0, s).mean(),
                     "Berkowitz LR": b.lr, "Berkowitz p": b.p_value,
                     "PIT sd of z": float(np.sqrt(b.sigma2))})  # fmt: skip
        pits.append(pd.DataFrame({"forecast": name, "pit": u}))
    return pd.DataFrame(rows).set_index("forecast"), pd.concat(pits, ignore_index=True)


def berkowitz_power(reps: int = 200) -> pd.DataFrame:
    """Share of samples where Berkowitz rejects at 5%, by sample length in trading days."""
    rng = np.random.default_rng(SEED + 3)
    rows = []
    for n in DAY_COUNTS:
        hits = dict.fromkeys(DENSITIES, 0)
        for _ in range(reps):
            r, sd = simulate_garch(n, rng)
            for name in DENSITIES:
                hits[name] += berkowitz_z(z_normal(r, 0.0, _forecast_sd(name, sd))).p_value < 0.05
        rows += [{"days": n, "forecast": k, "rejected": v / reps} for k, v in hits.items()]
    return pd.DataFrame(rows)


def tail_table(n_long: int = 200_000, n_short: int = 1_000, reps: int = 200) -> pd.DataFrame:
    """Mean pinball (VaR) and FZ0 (VaR and ES) losses at 2.5%, and how often the truth wins.

    Long sample: mean losses relative to the true forecast. Short samples (four years): share
    in which the true forecast has the lower FZ0 loss than each alternative.
    """
    z = float(stats.norm.ppf(TAIL))
    es_mult = -float(stats.norm.pdf(z)) / TAIL

    def losses(r: np.ndarray, sd: np.ndarray, name: str) -> tuple[float, float]:
        s = _forecast_sd(name, sd)
        v, e = z * s, es_mult * s
        return scores.pinball(r, v, TAIL).mean(), scores.fz0(r, v, e, TAIL).mean()

    r, sd = simulate_garch(n_long, np.random.default_rng(SEED + 4))
    long = {name: losses(r, sd, name) for name in DENSITIES}
    rng = np.random.default_rng(SEED + 5)
    wins = dict.fromkeys(DENSITIES, 0)
    for _ in range(reps):
        rs, sds = simulate_garch(n_short, rng)
        true_fz = losses(rs, sds, "true GARCH variance")[1]
        for name in DENSITIES:
            wins[name] += true_fz < losses(rs, sds, name)[1]
    base_pb, base_fz = long["true GARCH variance"]
    rows = [{"forecast": k, "pinball vs truth": pb / base_pb, "FZ0 minus truth": fz - base_fz,
             "truth has lower FZ0 (4-year samples)": wins[k] / reps}
            for k, (pb, fz) in long.items()]  # fmt: skip
    return pd.DataFrame(rows).set_index("forecast")
