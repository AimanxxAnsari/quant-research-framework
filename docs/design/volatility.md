# Volatility models and forecast evaluation (Pillar 11)

Package: `src/quant_research/vol/`. Decisions: [ADR-0060](../decisions/ADR-0060-pillar11-scope-on-public-data.md)
(scope), [ADR-0061](../decisions/ADR-0061-volatility-forecast-conventions.md) (conventions).

## Purpose
Forecast the variance of daily FX and Treasury returns with the GARCH family, a HAR model and
two simple baselines. Then judge the forecasts with losses that stay honest when the target is
noisy, and measure their economic value by volatility targeting. Pillar 9 (risk engine) reuses
the forecasts through the `VolatilityModel` interface.

## Steps
| Step | Content | Status |
|---|---|---|
| 11.1 | `VolatilityModel` interface, the nine models, rolling forecaster, simulator, known-answer tests | merged (#18) |
| 11.2 | Evaluation: QLIKE and MSE, Mincer-Zarnowitz with HAC errors, Diebold-Mariano, Model Confidence Set; simulation study reproducing Patton (2011) | merged (#24) |
| 11.3 | Pre-registration of the real-data comparison | merged and tagged (#22); 30Y deviation (#27) |
| 11.4 | Real-data study, volatility targeting, README section | merged (#31); write-up in [PROJECT.md](../projects/pillar-11/PROJECT.md) |

## Units
Inputs are daily log returns as decimals. A forecast for horizon $h$ made at the close of day
$o$ is the expected sum of squared returns over the next $h$ days:

$$\hat V_{o,h} = \mathbb{E}_o\Big[\sum_{k=1}^{h} r_{o+k}^2\Big].$$

All models assume a zero mean, so this is also the variance of the $h$-day return.

## Modules
| Module | Contents |
|---|---|
| `base.py` | `VolatilityModel` and `FittedVolatility` protocols, `VolatilityEstimationError`, input checks |
| `garch.py` | `Garch(kind, dist)`: GARCH, GJR, EGARCH with normal or Student-t errors, fitted with `arch` |
| `har.py` | `Har(horizons)`: direct multi-horizon HAR on squared daily returns |
| `baselines.py` | `Ewma` (RiskMetrics, lambda 0.94) and `RollingMean` (21 days) |
| `rolling.py` | `rolling_forecasts(model, returns, RollingSpec)`: refit on a schedule, forecast daily |
| `simulate.py` | `GarchSpec`, `simulate_garch`: returns with a known true variance; `oracle(spec)`: a fitted model holding the true parameters |
| `targeting.py` | `target_weights`, `run_targeting`, `par_bond_duration`, `treasury_cost`, scale-free `metrics`, `bootstrap_difference` and `sharpe_difference` (paired stationary bootstrap) |
| `evaluate.py` | Losses (MSE, QLIKE robust; MAE, MSE-log, MSE-SD not), `optimal_scale`, `realised_target`, `mincer_zarnowitz`, `diebold_mariano`, `model_confidence_set` |

## Models
With $r_t = \sigma_t z_t$ and $z_t$ unit-variance normal or Student-t:

$$\text{GARCH:}\quad \sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$$

$$\text{GJR:}\quad \sigma_t^2 = \omega + (\alpha + \gamma\,\mathbf{1}[r_{t-1}<0])\, r_{t-1}^2 + \beta \sigma_{t-1}^2$$

$$\text{EGARCH:}\quad \ln\sigma_t^2 = \omega + \alpha\big(|z_{t-1}| - \sqrt{2/\pi}\big) + \gamma z_{t-1} + \beta \ln\sigma_{t-1}^2$$

For GARCH and GJR the multi-step forecast has a closed form, with persistence
$p = \alpha + \gamma/2 + \beta$ and long-run variance $\bar v = \omega/(1-p)$:

$$\mathbb{E}_o[\sigma_{o+k}^2] = \bar v + p^{k-1}\big(\sigma_{o+1}^2 - \bar v\big).$$

EGARCH has none beyond one day. It is simulated with one fixed matrix of antithetic
innovations per fitted model, shared by all origins (ADR-0061).

HAR, for each horizon $h$ separately, fitted by OLS:

$$\sum_{k=1}^{h} r_{o+k}^2 = b_0 + b_d\, r_o^2 + b_w \tfrac{1}{5}\sum_{j=0}^{4} r_{o-j}^2 + b_m \tfrac{1}{22}\sum_{j=0}^{21} r_{o-j}^2 + e_{o,h}.$$

Baselines: EWMA $f_o = \lambda f_{o-1} + (1-\lambda) r_o^2$, and the mean of the last 21 squared
returns. Both give $h f_o$ for horizon $h$.

## Interface contract
`FittedVolatility.forecast(returns, start, horizons)` returns one row per origin
`o = start .. len(returns) - 1`. Row `o` may use `returns[: o + 1]` and nothing later. Every
model is tested by cutting the input after an origin and checking the row does not change.

`rolling_forecasts` refits at origin `min_train - 1` and then every `refit_every` days, on all
data so far (or the last `window` days). Between refits the parameters stay frozen. A refit
that fails keeps the previous parameters, logs a warning and is marked in `refits`.

## Known answers (tested)
| Check | Expected |
|---|---|
| GARCH simulation, 200,000 days | sample variance within 3% of $\omega/(1-\alpha-\beta)$ |
| GJR simulation | response to $r_{t-1}^2$ is exactly $\alpha+\gamma$ after a fall and $\alpha$ after a rise |
| Fit on 10,000 simulated days (GARCH-t, GARCH-N, GJR-t, EGARCH-t) | $\alpha, \beta, \gamma$ within 0.03, $\nu$ within 1.5, $\omega$ within 40% (EGARCH within 0.15) |
| Filter with the true parameters | next-day variance equals the true variance to 1e-6 once the start-up value has washed out (tests the percent-to-decimal conversion of $\omega$) |
| GARCH and GJR multi-step | equals the closed form above to 1e-9 |
| EGARCH with $\alpha=\gamma=0$ | equals the deterministic log-variance recursion |
| EGARCH simulation, 40,000 paths | day 1 equals `arch` exactly; 22-day sum within 2% of `arch`'s own simulation |
| EWMA | equals `stats.volatility.ewma_variance` shifted one day |
| HAR | coefficients equal statsmodels OLS; on constant-variance data the fitted value is $h\sigma^2$ within 2% and the dynamic coefficients are small; on GARCH data the 22-day forecast is unbiased within 5% |
| All nine models | no look-ahead; forecasts positive and rising with horizon; NaN, all-zero, 2-D input and bad horizons rejected |
| Rolling forecaster | refits on schedule with data up to the refit day; window length fixed; failed refit reuses the previous fit; equals a direct forecast from each refit; unchanged when later data is removed |

## Evaluation (step 11.2)
The proxy for an $h$-day forecast is $y_{o,h} = \sum_{k=1}^{h} r_{o+k}^2$. Patton (2011): a loss
ranks forecasts the same way against an unbiased proxy as against the true variance only if it
is in a family that includes MSE and QLIKE. We use

$$\text{QLIKE}(f, y) = \frac{y}{f} + \ln f,$$

Patton's normalised form minus a term in $y$ alone, so it accepts $y = 0$ (an unchanged fixing)
and gives identical loss differences. If $y = \sigma^2 X/m$ with $X \sim \chi^2_m$, the
forecast $k\sigma^2$ that minimises each expected loss is

| Loss | $k$ | $m = 1$ |
|---|---|---|
| MSE, QLIKE | 1 | 1 |
| MAE | median of $\chi^2_m$ divided by $m$ | 0.455 |
| MSE-log | $\exp(\psi(m/2) + \ln(2/m))$ | 0.281 |
| MSE-SD | $\big(\sqrt{2/m}\,\Gamma(\tfrac{m+1}{2})/\Gamma(\tfrac{m}{2})\big)^2$ | $2/\pi$ |

Inference uses Newey-West errors with $\max(\lfloor 4 (n/100)^{2/9} \rfloor, h-1)$ lags. The
MCS (Hansen, Lunde and Nason 2011, `arch`) uses the range statistic and a stationary bootstrap
with mean block length $\max(h, n^{1/3})$.

Known answers (tested): the closed-form scales above; simulated optimal scales within 2% of
them for every loss at $m = 1, 5, 22$ on 400,000 draws; Mincer-Zarnowitz equal to statsmodels
with HAC errors; the true forecast passes MZ and half of it fails; DM size 3 to 7.5% with
independent losses; the MCS keeps the truth and drops half of it.

Known weakness: with overlapping 22-day losses, DM with Newey-West errors rejects 10 to 13% of
the time at a nominal 5% (more lags help only a little). The study measures this and the
real-data comparison has to read 22-day DM p-values with it in mind.

## Volatility targeting (step 11.4)
Weight set at the close of day $t$ and earned on day $t+1$:

$$w_t = \min\Big(4,\ \frac{\sigma^*}{\sqrt{252\, \hat V_{t,1}}}\Big),\qquad
r^{\text{net}}_{t+1} = w_t\, r^{\text{ex}}_{t+1} - c_t\, |w_t - w_{t-1}|$$

with $\sigma^*$ the series' annualised volatility over its first 1,000 returns and $c_t$ the
one-way cost: 1 bp for FX, and for Treasuries 0.25 bp of yield times the par-bond modified
duration $D = (1 - (1 + y/2)^{-2T})/y$. Excess returns: FX spot plus the foreign short rate
minus the dollar rate (ADR-0008); Treasuries total return minus the dollar rate.

Known answers (tested): the duration equals the numerical price derivative of a par bond to
1e-6 at three yields and three maturities and tends to $T$ at zero yield; targeting with the
true GARCH variance gives a realised volatility within 3% of the target and less than half the
volatility of volatility; Sharpe, skewness and volatility of volatility are unchanged by
leverage; the paired bootstrap finds a clearly better strategy and rarely rejects equal ones.

## Real-data study (step 11.4)
`studies/pillar11_real_data.py` holds the registered constants (float dates, horizons, refit
schedule, costs, seeds, the constructed 30Y window). `pillar11_real_run.py` does one series in
its own process; forecasts are cached under the data folder, keyed by the series' last date
and length. `pillar11_real.py` refuses to run before the `pillar11-preregistration` tag,
applies Holm within the registered families and saves the tables. `pillar11_report.py` turns
the saved tables into the README text and charts.

## Rejected alternatives
- **Our own GARCH likelihood code.** `arch` is tested, fast (six fits on 2,000 days in about
  0.1 s) and already a dependency. Tests check our use of it against closed forms.
- **`arch`'s own EGARCH simulation.** Its random draws depend on how many origins are
  forecast at once, so cutting the sample changes earlier forecasts.
- **The HLN small-sample DM correction.** Derived for a rectangular kernel with $h-1$ lags,
  which can give a negative variance; the Bartlett kernel never does.
- **Refitting every day.** 21 times the cost for parameters that barely move.
- **A daily HAR iterated forward** to longer horizons. A direct regression per horizon is the
  usual choice and avoids compounding errors from a noisy daily equation.
