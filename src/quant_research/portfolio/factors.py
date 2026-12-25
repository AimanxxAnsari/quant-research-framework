"""Factors built from our own data (ADR-0050, ADR-0054): curve level, slope and curvature, the
FX dollar and carry factors, factor exposures and a factor-model covariance.

Curve factors (yields in percent, tenors in years; no look-ahead, each day uses that day only):

* empirical (Diebold and Li 2006): level = (y_s + y_m + y_l) / 3, slope = y_l - y_s,
  curvature = 2 y_m - y_s - y_l, with short / medium / long tenors 0.25, 2 and 10 years;
* Nelson-Siegel betas from a fixed-decay OLS each day (``curves.fit_fixed``);
* PCA scores (``curve_pca``).

FX factors (Lustig, Roussanov and Verdelhan 2011), from per-period log excess returns of
holding each currency against USD, rx_{t+1} = dq_{t+1} - fp_t (``currency_excess_returns``),
and a signal known at the start of each period (interest differentials, already lagged as
Pillar 7 lags OECD rates):

* dollar: the equal-weighted average rx over currencies with a signal
  (``trend.portfolios.equal_weights``);
* carry: long the k highest and short the k lowest signals (``top_bottom_weights``, the
  Pillar 7 rule), so the common dollar move cancels.

Weights chosen at date t earn the return of period (t, t+1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm

from quant_research.errors import EmptySeriesError, MisalignedDataError, MissingValuesError
from quant_research.portfolio.covariance import check_covariance
from quant_research.portfolio.curves import DIEBOLD_LI_TAU, loadings
from quant_research.trend.carry import forward_premium
from quant_research.trend.portfolios import equal_weights, top_bottom_weights

FloatArray = npt.NDArray[np.float64]
CURVE_TENORS = (0.25, 2.0, 10.0)  # short, medium, long, years
CARRY_K = 3
CARRY_MIN_ASSETS = 6


def _tenor_column(yields: pd.DataFrame, tenor: float) -> pd.Series:
    cols = np.asarray(yields.columns, dtype=float)
    hit = np.isclose(cols, tenor)
    if not hit.any():
        raise MisalignedDataError(f"no {tenor}-year column among {list(yields.columns)}")
    return yields.iloc[:, int(np.argmax(hit))]


def empirical_curve_factors(
    yields: pd.DataFrame, tenors: tuple[float, float, float] = CURVE_TENORS
) -> pd.DataFrame:
    """Level, slope and curvature from three tenors (columns are maturities in years)."""
    if yields.empty:
        raise EmptySeriesError("no yields")
    s, m, lng = (_tenor_column(yields, t) for t in tenors)
    out = pd.DataFrame({"level": (s + m + lng) / 3.0, "slope": lng - s,
                        "curvature": 2.0 * m - s - lng})  # fmt: skip
    if out.isna().to_numpy().any():
        raise MissingValuesError("a tenor used by the curve factors has NaNs")
    return out


def nelson_siegel_factors(yields: pd.DataFrame, tau: float = DIEBOLD_LI_TAU) -> pd.DataFrame:
    """Daily Nelson-Siegel betas by OLS with a fixed decay (one solve for all days)."""
    if yields.empty:
        raise EmptySeriesError("no yields")
    y = yields.to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise MissingValuesError("yields contain NaN")
    load = loadings(np.asarray(yields.columns, dtype=float), tau)
    beta, *_ = np.linalg.lstsq(load, y.T, rcond=None)
    return pd.DataFrame(beta.T, index=yields.index, columns=["level", "slope", "curvature"])


def currency_excess_returns(log_price: pd.DataFrame, differentials: pd.DataFrame,
                            year_fraction: pd.Series) -> pd.DataFrame:  # fmt: skip
    """Log excess return of holding each currency over (t-1, t]: the change in its log USD
    price minus the forward premium known at t-1 (``trend.carry.forward_premium``). The first
    row is NaN."""
    if not (log_price.index.equals(differentials.index)
            and list(log_price.columns) == list(differentials.columns)):  # fmt: skip
        raise MisalignedDataError("prices and differentials must share dates and currencies")
    fp = forward_premium(differentials, year_fraction)
    return log_price.diff() - fp.shift(1)


def _apply(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    held = weights.shift(1).fillna(0.0)  # chosen at t-1, earn the return of (t-1, t]
    gap = (held != 0.0) & returns.isna()
    if gap.to_numpy().any():
        first = gap.any(axis=1).idxmax()
        raise MissingValuesError(f"a held currency has no return for the period ending {first}")
    out = (held * returns.fillna(0.0)).sum(axis=1)
    return out.where(held.abs().sum(axis=1) > 0).iloc[1:]


def fx_factors(excess_returns: pd.DataFrame, signal: pd.DataFrame, k: int = CARRY_K,
               min_assets: int = CARRY_MIN_ASSETS) -> pd.DataFrame:  # fmt: skip
    """Dollar and carry factor returns per period (NaN where no position was held).
    ``signal`` at t is what is known when the period starting at t is chosen; it must be NaN
    where the currency cannot be held. Raises ``MissingValuesError`` if a held currency then
    has no return, rather than counting it as zero."""
    if not (excess_returns.index.equals(signal.index)
            and list(excess_returns.columns) == list(signal.columns)):  # fmt: skip
        raise MisalignedDataError("returns and signal must share dates and currencies")
    # eligible at t: a signal known at t and a price at t (a return into t, or the first row);
    # nothing from after t decides who is held
    priced = excess_returns.notna()
    priced.iloc[0] = True
    live = signal.where(priced)
    return pd.DataFrame({
        "dollar": _apply(equal_weights(live), excess_returns),
        "carry": _apply(top_bottom_weights(live, k, min_assets), excess_returns),
    })  # fmt: skip


@dataclass(frozen=True)
class Exposures:
    """Per asset: intercept (per period), factor betas, their HAC t-statistics and R^2."""

    alpha: pd.Series
    betas: pd.DataFrame
    t_stats: pd.DataFrame
    r2: pd.Series
    resid_var: pd.Series


def factor_exposures(returns: pd.DataFrame, factors: pd.DataFrame, hac_lags: int) -> Exposures:
    """OLS of each asset's returns on the factors with an intercept; Newey-West t-statistics
    with ``hac_lags`` lags. Rows with any NaN are dropped per asset."""
    if not returns.index.equals(factors.index):
        raise MisalignedDataError("returns and factors must share dates")
    rows: dict[str, dict[str, float]] = {}
    tstat: dict[str, dict[str, float]] = {}
    for name in returns.columns:
        d = pd.concat([returns[name], factors], axis=1).dropna()
        if len(d) <= factors.shape[1] + 2:
            raise EmptySeriesError(f"too few observations for {name}")
        x = sm.add_constant(d[factors.columns].to_numpy(dtype=float))
        res = sm.OLS(d[name].to_numpy(dtype=float), x).fit(
            cov_type="HAC", cov_kwds={"maxlags": hac_lags}
        )
        keys = ["alpha", *map(str, factors.columns)]
        rows[str(name)] = {
            **dict(zip(keys, map(float, res.params), strict=True)),
            "r2": float(res.rsquared),
            "resid_var": float(res.mse_resid),
        }
        tstat[str(name)] = dict(zip(keys, map(float, res.tvalues), strict=True))  # fmt: skip
    table, tt = pd.DataFrame(rows).T, pd.DataFrame(tstat).T
    cols = [str(c) for c in factors.columns]
    return Exposures(table["alpha"], table[cols], tt, table["r2"], table["resid_var"])


def factor_covariance(betas: npt.ArrayLike, factor_cov: npt.ArrayLike,
                      resid_var: npt.ArrayLike) -> FloatArray:  # fmt: skip
    """B Sigma_f B' + diag(resid_var): positive semidefinite by construction, checked."""
    b = np.atleast_2d(np.asarray(betas, dtype=float))
    f = check_covariance(factor_cov)
    d = np.asarray(resid_var, dtype=float)
    if b.shape[1] != f.shape[0] or d.shape != (b.shape[0],):
        raise MisalignedDataError("betas (assets, k), factor_cov (k, k), resid_var (assets,)")
    if (d < 0).any():
        raise MisalignedDataError("residual variances must be non-negative")
    return check_covariance(b @ f @ b.T + np.diag(d))
