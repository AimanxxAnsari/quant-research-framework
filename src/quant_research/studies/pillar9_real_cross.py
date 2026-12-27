"""Pillar 9 real-data study: the cross-sectional exploratory work (pre-registration section 6).

    correlation   calm against stressed correlation of the 16 series (inside the stress
                  windows against outside them) and Longin-Solnik exceedance correlation at
                  the 5% and 95% tails, averaged within FX-FX, UST-UST and FX-UST pairs
    copulas       Gaussian and t copulas on the full-sample GARCH-t residuals of the 16
                  series: nu, log-likelihood, AIC, the probability that all 16 fall below
                  their 1% quantile together, and a Monte Carlo VaR and ES of the equal-risk
                  book (weights of the last refit, FHS margins scaled to the next-day GARCH
                  volatility)
    curve         level, slope and curvature shocks of 3 daily sds from a PCA of the seven
                  yields' daily changes (days on which all seven exist on consecutive
                  observations), at 1 and 10 days, applied to an equal-risk book of the seven
                  par bonds (covariance of the last 756 common-calendar returns, durations at
                  the last curve), and the reverse stress scenario in the 99% region

Units: returns and losses are decimal fractions of book value; yields are decimal.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from quant_research.errors import InvalidParameterError
from quant_research.pairs.pca import CurvePCA, pca
from quant_research.risk.copula import (
    GaussianCopula,
    StudentTCopula,
    fit_gaussian_copula,
    fit_t_copula,
    joint_crash_probability,
    pseudo_observations,
)
from quant_research.risk.measures import standardised_residuals
from quant_research.risk.portfolio import (
    copula_book_risk,
    equal_risk_weights,
    exceedance_correlation,
    split_correlation,
)
from quant_research.risk.stress import (
    STRESS_WINDOWS,
    bond_book_pnl,
    curve_shocks,
    factor_sds,
    linear_reverse_stress,
    plausibility_radius,
    reverse_stress,
)
from quant_research.studies import pillar9_real_data as d
from quant_research.studies.pillar11_real_data import BOND_LABEL, FX_START
from quant_research.vol.garch import Garch
from quant_research.vol.targeting import par_bond_duration

log = logging.getLogger(__name__)

EXCEEDANCE_Q = (0.05, 0.95)


def _group(a: str, b: str) -> str:
    fa, fb = a in FX_START, b in FX_START
    return "FX-FX" if fa and fb else "UST-UST" if not (fa or fb) else "FX-UST"


def stressed_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    m = np.zeros(len(dates), dtype=bool)
    for w in STRESS_WINDOWS:
        m |= np.asarray((dates >= pd.Timestamp(w.start)) & (dates <= pd.Timestamp(w.end)))
    return m


def correlation_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean pairwise correlations by pair group: calm, stressed, and in each joint tail."""
    x = panel.to_numpy(dtype=float)
    mask = stressed_mask(pd.DatetimeIndex(panel.index))
    calm, stressed = split_correlation(x, mask)
    cols = list(panel.columns)
    rows: dict[str, dict[str, list[float]]] = {}
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            g = rows.setdefault(_group(cols[i], cols[j]), {})
            g.setdefault("calm", []).append(calm[i, j])
            g.setdefault("stressed", []).append(stressed[i, j])
            for q in EXCEEDANCE_Q:
                try:
                    c = exceedance_correlation(x[:, i], x[:, j], q)
                except InvalidParameterError:
                    continue  # fewer than 30 joint exceedances: left out and counted
                g.setdefault(f"exceed {q:g}", []).append(c)
    out = []
    for group, vals in rows.items():
        rec: dict[str, object] = {"pairs": group, "n_pairs": len(vals["calm"]),
                                  "calm_days": int((~mask).sum()),
                                  "stressed_days": int(mask.sum())}  # fmt: skip
        for k, v in vals.items():
            rec[k] = float(np.mean(v))
            if k.startswith("exceed"):
                rec[f"n {k}"] = len(v)
        out.append(rec)
    return pd.DataFrame(out)


def _residuals(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """GARCH-t residuals of each column (full sample) and each next-day volatility."""
    zs, sig = [], []
    for c in panel.columns:
        x = panel[c].to_numpy(dtype=float)
        fitted = Garch("garch", "t", accept_boundary=True).fit(x)
        zs.append(standardised_residuals(fitted, x))
        sig.append(math.sqrt(float(fitted.forecast(x, x.size - 1, (1,))[-1, 0])))
    return np.column_stack(zs), np.array(sig)


def copula_table(
    panel: pd.DataFrame, weights: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    """Gaussian and t copulas on the residuals; joint crash and book risk under each.

    The full-sample GARCH fits accept boundary fits: one fit per series, used only to filter
    the residuals, and a failed fit would drop the whole exploratory table."""
    z, sig = _residuals(panel)
    u = pseudo_observations(z)
    margins = [(lambda q, s=s, col=z[:, i]: s * np.quantile(col, q)) for i, s in enumerate(sig)]
    d_ = z.shape[1]
    out = []
    for cop in (fit_gaussian_copula(z), fit_t_copula(z)):
        ll = float(cop.logpdf(u).sum())
        k = d_ * (d_ - 1) // 2 + (1 if isinstance(cop, StudentTCopula) else 0)
        risk = copula_book_risk(cop, margins, weights, d.COPULA_SIMS, rng)
        tail = float("nan")
        if isinstance(cop, StudentTCopula):
            lam = cop.tail_dependence()
            tail = float(lam[np.triu_indices(d_, 1)].mean())
        out.append({"copula": "Gaussian" if isinstance(cop, GaussianCopula) else "t",
                    "nu": getattr(cop, "nu", float("nan")), "loglik": ll, "aic": 2 * k - 2 * ll,
                    "mean_tail_dependence": tail,
                    "joint_crash_all": joint_crash_probability(cop, 0.01, rng),
                    "var99": risk.var99, "var975": risk.var975, "es975": risk.es975,
                    "days": int(z.shape[0])})  # fmt: skip
    return pd.DataFrame(out)


def _curve_pca(y: pd.DataFrame) -> tuple[CurvePCA, np.ndarray]:
    dy = y.diff().dropna().to_numpy(dtype=float)  # never across a missing tenor
    fit = pca(dy, 3, correlation=False)
    return CurvePCA(fit.vectors, y.dropna().mean().to_numpy(), fit.explained), dy


def curve_table(y: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """PCA shocks and the reverse stress scenario for the equal-risk par-bond book."""
    fit, dy = _curve_pca(y)
    last = y.dropna().iloc[-1].to_numpy(dtype=float)
    mats = np.array(d.MATURITIES, dtype=float)
    dur = np.array([par_bond_duration(np.array([last[i]]), m)[0] for i, m in enumerate(mats)])
    conv = dur * dur  # rough par-bond convexity, as in the simulation (step 9.3)
    bonds = panel[[BOND_LABEL[m] for m in d.MATURITIES]].to_numpy(dtype=float)[-d.ERC_WINDOW :]
    w = equal_risk_weights(np.cov(bonds, rowvar=False))
    sds = factor_sds(dy, fit)
    cov_y = np.cov(dy, rowvar=False)
    level = fit.loadings[:, 0]

    def level_share(x: np.ndarray) -> float:
        return float((level @ x) ** 2 / (x @ x))

    def book_loss(x: np.ndarray) -> float:
        return -float(bond_book_pnl(x, w, dur, conv)[0])

    rows = []
    for h in (1, d.TEN_DAY):
        for j, name in enumerate(("level", "slope", "curvature")):
            for sign in (1.0, -1.0):
                shock = sign * curve_shocks(fit, sds, d.SHOCK_SIZE, h)[j]
                rows.append({"scenario": f"{name} {'+' if sign > 0 else '-'}{d.SHOCK_SIZE:g} sd",
                             "days": h, "loss": book_loss(shock), "distance": d.SHOCK_SIZE,
                             "level_share": level_share(shock)})  # fmt: skip
        k = plausibility_radius(len(mats), d.PLAUSIBILITY)
        lin = linear_reverse_stress(cov_y * h, -w * dur, k)
        rev = reverse_stress(cov_y * h, book_loss, k, lin.scenario)
        rows.append({"scenario": "reverse stress (99% region)", "days": h,
                     "loss": rev.loss, "distance": rev.distance,
                     "level_share": level_share(rev.scenario)})  # fmt: skip
    through = y.dropna().index[-1]
    meta = {"curve_days": int(dy.shape[0]), "curve_through": f"{through:%Y-%m-%d}",
            "explained": [float(e) for e in fit.explained],
            "weights": [float(v) for v in w], "durations": [float(v) for v in dur]}  # fmt: skip
    out = pd.DataFrame(rows)
    out.attrs["meta"] = meta
    return out


def cross_job(data: d.RiskData) -> dict[str, pd.DataFrame]:
    """All cross-sectional exploratory tables."""
    rng = np.random.default_rng([d.SEED, 99])
    log.info("cross-sectional: correlation")
    corr = correlation_table(data.panel)
    log.info("cross-sectional: copulas")
    cop = copula_table(data.panel, data.erc_weights.iloc[-1].to_numpy(dtype=float), rng)
    log.info("cross-sectional: curve")
    curve = curve_table(data.yields, data.panel)
    meta = curve.attrs.pop("meta")
    curve_meta = pd.DataFrame([{"key": k, "value": str(v)} for k, v in meta.items()])
    return {"correlation": corr, "copula": cop, "curve_stress": curve, "curve_meta": curve_meta}
