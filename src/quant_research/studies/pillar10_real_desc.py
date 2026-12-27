"""Pillar 10, step 10.6: the descriptive parts of the real-data study (pre-registration
section 8). Nothing here is a test or feeds a decision.

* Curve models on the Treasury par curve from 1993-10-01: the tenors quoted every day since
  then without the 30-year (3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y), days with any tenor missing
  dropped and counted. Daily Svensson fits to par yields (``curves.fit_svensson_par``), fit
  RMSE by year, PCA of daily changes, and Nelson-Siegel factor paths (fixed decay, fitted to
  the par yields as quoted, so the betas describe the par curve).
* Short rates: Vasicek and CIR by exact MLE on the 3-month constant-maturity yield (DGS3MO),
  one value per month (the last quote of the month), percent / 100. CIR needs positive rates;
  quotes of 0.00% are floored at half the quoting tick (0.005%) and counted.
* Factors (ADR-0054) per month: changes in curve level, slope and curvature between decision
  dates, and the FX dollar and carry factor returns, aligned with the portfolios' months;
  exposures of the eight portfolios and the Pillar 7 headline strategies with Newey-West
  t-statistics.

Live FRED and Treasury data: the run states its "data through" date.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.backtest.market import Market
from quant_research.data import access
from quant_research.data.settings import Settings
from quant_research.portfolio.curve_pca import fit_curve_pca
from quant_research.portfolio.curves import fit_svensson_par
from quant_research.portfolio.errors import EstimationError
from quant_research.portfolio.factors import (
    currency_excess_returns,
    empirical_curve_factors,
    factor_exposures,
    fx_factors,
    nelson_siegel_factors,
)
from quant_research.portfolio.shortrate import (
    ShortRateParams,
    cir_fit,
    cir_loglik,
    feller,
    standard_errors,
    vasicek_fit,
    vasicek_loglik,
)
from quant_research.studies.pillar7_fx import CURRENCIES
from quant_research.trend.carry import year_fractions
from quant_research.trend.evaluate import nw_lags
from quant_research.trend.strategies import known_differentials

log = logging.getLogger(__name__)

PAR_TENORS = {"3M": 0.25, "6M": 0.5, "1Y": 1.0, "2Y": 2.0, "3Y": 3.0, "5Y": 5.0, "7Y": 7.0,
              "10Y": 10.0, "20Y": 20.0}  # fmt: skip
PAR_START = "1993-10-01"
SHORT_RATE = "DGS3MO"
RATE_FLOOR = 0.00005  # half of the 0.01% quoting tick, as a decimal
DT_MONTH = 1.0 / 12.0
PILLAR7_SERIES = {  # file, column -> label
    ("fx_carry_monthly.csv", "top_bottom"): "P7 FX carry",
    ("bond_carry_monthly.csv", "top_bottom"): "P7 bond carry",
    ("momentum_monthly.csv", "xs_top_bottom"): "P7 FX momentum",
    ("momentum_monthly.csv", "trend_all"): "P7 trend",
}


@dataclass(frozen=True)
class ParCurve:
    """Daily par yields in percent, columns in years; and how many days were dropped."""

    yields: pd.DataFrame
    dropped_days: int


def par_curve(settings: Settings) -> ParCurve:
    ids = [f"UST_PAR_{k}" for k in PAR_TENORS]
    raw = access.series(settings, ids, start=PAR_START)
    raw.index = pd.DatetimeIndex(raw.index)
    raw.columns = list(PAR_TENORS.values())
    clean = raw.dropna(how="any")
    return ParCurve(clean, int(len(raw) - len(clean)))


def _fit_day(args: tuple[np.ndarray, np.ndarray]) -> list[float]:
    n, y = args
    try:
        f = fit_svensson_par(n, y)
    except EstimationError:
        return [np.nan] * 7
    p = f.params
    return [p.b0, p.b1, p.b2, p.b3, p.tau1, float(p.tau2 or np.nan), f.rmse]


def svensson_fits(curve: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """One Svensson fit per day: parameters and the RMSE of the par yields, in percent.
    A day whose fit does not converge is NaN (counted in the report)."""
    n = np.asarray(curve.columns, dtype=float)
    jobs = [(n, row) for row in curve.to_numpy(dtype=float)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_fit_day, jobs, chunksize=64))
    cols = ["b0", "b1", "b2", "b3", "tau1", "tau2", "rmse"]
    return pd.DataFrame(rows, index=curve.index, columns=cols)


def rmse_by_year(fits: pd.DataFrame) -> pd.DataFrame:
    g = fits["rmse"].groupby(pd.DatetimeIndex(fits.index).year)
    out = pd.DataFrame(
        {
            "median_bp": g.median() * 100,
            "p95_bp": g.quantile(0.95) * 100,
            "days": g.size(),
            "failed": g.apply(lambda s: int(s.isna().sum())),
        }
    )
    out.index.name = "year"
    return out


def curve_pca_table(curve: pd.DataFrame) -> pd.DataFrame:
    """Loadings of the first three principal components of daily changes, and the share of
    variance each explains."""
    fit = fit_curve_pca(curve.to_numpy(dtype=float), k=3)
    out = pd.DataFrame(fit.loadings, index=[f"{c:g}" for c in curve.columns],
                       columns=["PC1", "PC2", "PC3"])  # fmt: skip
    out.loc["explained"] = fit.explained
    out.index.name = "tenor"
    return out


def ns_paths(curve: pd.DataFrame) -> pd.DataFrame:
    """Nelson-Siegel betas (fixed Diebold-Li decay) at each month end, in percent."""
    betas = nelson_siegel_factors(curve)
    return betas.groupby(pd.DatetimeIndex(betas.index).to_period("M")).last().to_timestamp("M")


def monthly_short_rate(settings: Settings) -> pd.Series:
    """DGS3MO at each month's last quote, as a decimal, indexed by month (period)."""
    raw = access.series(settings, [SHORT_RATE])[SHORT_RATE].dropna()
    raw.index = pd.DatetimeIndex(raw.index)
    return raw.groupby(raw.index.to_period("M")).last() / 100.0


def short_rate_table(monthly: pd.Series) -> tuple[pd.DataFrame, dict[str, float | str]]:
    """Vasicek and CIR exact MLE with standard errors on a monthly decimal rate series."""
    floored = int((monthly < RATE_FLOOR).sum())
    r = monthly.to_numpy(dtype=float)
    rows = {}
    vas = vasicek_fit(r, DT_MONTH)
    rows["Vasicek"] = _row(vas, standard_errors(vasicek_loglik, vas, r, DT_MONTH))
    rc = np.maximum(r, RATE_FLOOR)
    cir = cir_fit(rc, DT_MONTH)
    rows["CIR"] = _row(cir, standard_errors(cir_loglik, cir, rc, DT_MONTH))
    rows["CIR"]["feller"] = float(feller(cir))
    meta: dict[str, float | str] = {
        "first": f"{monthly.index[0]}", "last": f"{monthly.index[-1]}", "months": len(r),
        "floored_months": floored, "loglik_vasicek": vasicek_loglik(vas, r, DT_MONTH),
        "loglik_cir": cir_loglik(cir, rc, DT_MONTH)}  # fmt: skip
    out = pd.DataFrame(rows).T
    out.index.name = "model"
    return out, meta


def _row(p: ShortRateParams, se: ShortRateParams) -> dict[str, float]:
    return {
        "kappa": p.kappa,
        "kappa_se": se.kappa,
        "theta": p.theta,
        "theta_se": se.theta,
        "sigma": p.sigma,
        "sigma_se": se.sigma,
        "half_life_years": np.log(2) / p.kappa,
    }


def _at(curve: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """The last curve on or before each date (no later information)."""
    return curve.reindex(curve.index.union(dates)).ffill().reindex(dates)


def factor_returns(market: Market, curve: pd.DataFrame, flags: dict[str, pd.Series],
                   decisions: pd.DatetimeIndex) -> pd.DataFrame:  # fmt: skip
    """Monthly factors indexed by the decision that starts the month, like the portfolio
    returns: changes in curve level, slope and curvature (percentage points) over the month,
    and the FX dollar and carry factor log excess returns over the month."""
    curve_f = empirical_curve_factors(_at(curve, decisions).dropna(how="any"))
    changes = curve_f.diff().shift(-1)
    days = next(iter(flags.values())).index
    all_flags = {a: flags.get(a, pd.Series(False, index=days)) for a in market.assets}
    diff = known_differentials(market, all_flags, decisions)[list(CURRENCIES)]
    px = market.close[list(CURRENCIES)].reindex(decisions)
    log_px = pd.DataFrame(np.log(px.to_numpy(dtype=float)), index=decisions, columns=px.columns)
    rx = currency_excess_returns(log_px, diff, year_fractions(decisions))
    fx = fx_factors(rx, diff).reindex(decisions).shift(-1)
    return pd.concat([changes, fx], axis=1, sort=True)


def pillar7_monthly(root: Path) -> pd.DataFrame:
    """The Pillar 7 headline monthly series as published (committed CSVs, 1x costs)."""
    cols = {}
    for (file, col), label in PILLAR7_SERIES.items():
        s = pd.read_csv(root / "reports" / "pillar7" / file, index_col=0, parse_dates=True)
        cols[label] = s[col]
    return pd.DataFrame(cols)


def exposures_table(returns: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Per series: monthly alpha, betas, their Newey-West t-statistics and R^2, on the months
    both exist. One lag count for all series, from the months with every factor present."""
    idx = returns.index.intersection(factors.index)
    r, f = returns.reindex(idx), factors.reindex(idx)
    ex = factor_exposures(r, f, nw_lags(int(f.notna().all(axis=1).sum())))
    out = pd.concat([ex.alpha.rename("alpha"), ex.betas,
                     ex.t_stats.add_prefix("t_"), ex.r2.rename("r2")], axis=1)  # fmt: skip
    out["months"] = [int(pd.concat([r[c], f], axis=1).dropna().shape[0]) for c in r.columns]
    out.index.name = "series"
    return out
