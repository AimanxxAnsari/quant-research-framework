"""Pillar 9 step 9.3: books, copulas, stress and horizon scaling on simulated markets.

Three experiments, all with fixed seeds and no real data:

1. Square-root-of-time. The true 10-day VaR and ES of a GARCH(1,1) process, simulated
   forward from different starting volatilities, against sqrt(10) times the true 1-day
   numbers. Normal and t(6) shocks.
2. Joint crashes. Four assets with the same t(5) margins and the same pairwise correlation,
   joined by a Gaussian or a t(4) copula: how often all four fall below their 1% quantile on
   the same day (from the multivariate CDF, with the Monte Carlo count kept as a check), and
   the equal-weight book's VaR and ES by Monte Carlo.
3. Curve stress. A synthetic seven-tenor Treasury curve driven by level, slope and curvature
   factors; an equal-risk book of par bonds; PCA shocks of 3 daily sds and the reverse stress
   scenario inside the 99% plausibility region.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from quant_research.pairs.pca import fit_curve_pca
from quant_research.risk.copula import GaussianCopula, StudentTCopula, joint_crash_probability
from quant_research.risk.horizon import sqrt_time_ratio
from quant_research.risk.portfolio import copula_book_risk, equal_risk_weights
from quant_research.risk.stress import (
    bond_book_pnl,
    curve_shocks,
    factor_sds,
    linear_reverse_stress,
    plausibility_radius,
    reverse_stress,
)
from quant_research.vol.simulate import GarchSpec
from quant_research.vol.targeting import par_bond_duration

SEED = 90_300
H = 10
START_MULTIPLES = tuple(float(x) for x in np.geomspace(0.25, 4.0, 9))
SHOCKS = {"normal": None, "t(6)": 6.0}
RHOS = (0.1, 0.3, 0.5, 0.7, 0.9)
COPULA_NU = 4.0
MARGIN_NU = 5.0
ASSET_VOL = 0.006  # daily
TENORS = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 30.0])
FACTOR_VOLS = np.array([6e-4, 2.5e-4, 1.2e-4])  # daily, decimal yield units
CURVE_DAYS = 2500
SHOCK_SIZE = 3.0
PLAUSIBILITY = 0.99
COPULA_SIMS = 1_000_000


def horizon_study(sims: int = 1_000_000, seed: int = SEED) -> pd.DataFrame:
    """Ratio of true 10-day VaR/ES to sqrt(10) x true 1-day, by starting variance multiple."""
    rng = np.random.default_rng(seed)
    rows = []
    for label, nu in SHOCKS.items():
        spec = GarchSpec(kind="garch", omega=2e-6, alpha=0.08, beta=0.90, nu=nu)
        v = spec.unconditional_variance
        for m in START_MULTIPLES:
            var_r, es_r = sqrt_time_ratio(spec, m * v, H, 0.99, sims, rng)
            rows.append({"shocks": label, "start": m, "var_ratio": var_r, "es_ratio": es_r})
    return pd.DataFrame(rows)


def _margin(u: np.ndarray) -> np.ndarray:
    return stats.t.ppf(u, MARGIN_NU) * math.sqrt((MARGIN_NU - 2) / MARGIN_NU) * ASSET_VOL


def copula_study(sims: int = COPULA_SIMS, d: int = 4, seed: int = SEED + 1) -> pd.DataFrame:
    """Joint-crash probability and book VaR/ES under Gaussian and t copulas."""
    rng = np.random.default_rng(seed)
    w = np.full(d, 1.0 / d)
    rows = []
    for rho in RHOS:
        corr = np.full((d, d), rho)
        np.fill_diagonal(corr, 1.0)
        for name, cop in (("Gaussian", GaussianCopula(corr)),
                          (f"t({COPULA_NU:g})", StudentTCopula(corr, COPULA_NU))):  # fmt: skip
            res = copula_book_risk(cop, [_margin] * d, w, sims, rng)
            exact = joint_crash_probability(cop, 0.01, rng)
            rows.append({"copula": name, "rho": rho, "joint_crash": exact,
                         "joint_crash_mc": res.joint_crash,
                         "var99": res.var99, "es975": res.es975})  # fmt: skip
    return pd.DataFrame(rows)


def _curve(rng: np.random.Generator) -> np.ndarray:
    x = (TENORS - 8.0) / 10.0
    load = np.column_stack([np.ones_like(x), x, x * x - 0.4])
    f = rng.standard_normal((CURVE_DAYS, 3)) * FACTOR_VOLS
    dy = f @ load.T + 1e-5 * rng.standard_normal((CURVE_DAYS, TENORS.size))
    return 0.03 + np.vstack([np.zeros(TENORS.size), np.cumsum(dy, axis=0)])


def stress_study(seed: int = SEED + 2) -> pd.DataFrame:
    """PCA shocks and the reverse stress scenario for an equal-risk par-bond book (losses as
    fractions of book value, positive = loss)."""
    y = _curve(np.random.default_rng(seed))
    dy = np.diff(y, axis=0)
    dur = np.array([par_bond_duration(np.array([y[-1, i]]), t)[0] for i, t in enumerate(TENORS)])
    conv = dur * dur  # rough convexity of a par bond, only for the reverse-stress search
    cov_y = np.cov(dy, rowvar=False)
    w = equal_risk_weights(np.outer(dur, dur) * cov_y)
    fit = fit_curve_pca(y, 3)
    sds = factor_sds(dy, fit)
    level = fit.loadings[:, 0]

    def level_share(x: np.ndarray) -> float:
        return float((level @ x) ** 2 / (x @ x))  # loadings have unit length

    rows = []
    for h in (1, H):
        for j, name in enumerate(("level", "slope", "curvature")):
            for sign in (1.0, -1.0):
                shock = sign * curve_shocks(fit, sds, SHOCK_SIZE, h)[j]
                loss = -float(bond_book_pnl(shock, w, dur, conv)[0])
                rows.append({"scenario": f"{name} {'+' if sign > 0 else '-'}{SHOCK_SIZE:g} sd",
                             "days": h, "loss": loss, "distance": abs(SHOCK_SIZE),
                             "level_share": level_share(shock)})  # fmt: skip
        k = plausibility_radius(TENORS.size, PLAUSIBILITY)
        cov_h = cov_y * h
        lin = linear_reverse_stress(cov_h, -w * dur, k)

        def book_loss(x: np.ndarray) -> float:
            return -float(bond_book_pnl(x, w, dur, conv)[0])

        rev = reverse_stress(cov_h, book_loss, k, lin.scenario)
        rows.append({"scenario": "reverse stress (99% region)", "days": h,
                     "loss": rev.loss, "distance": rev.distance,
                     "level_share": level_share(rev.scenario)})  # fmt: skip
    return pd.DataFrame(rows)
