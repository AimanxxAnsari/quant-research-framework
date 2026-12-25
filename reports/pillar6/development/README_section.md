### Real data: development period

Pre-registered in [docs/projects/pillar-6/PREREGISTRATION.md](docs/projects/pillar-6/PREREGISTRATION.md)
(tag `pillar6-preregistration`) before any statistic below existed. Trading half-years from
1973-01-02 to 2019-12-31; public FRED data, so the numbers reproduce with your own
free key (`uv run qrf study pillar6-real`). Holdout A (2020 on) is opened separately, once.

- After allowing for the search, no family passes the SPA test: the data cannot tell the best trial apart from luck.
- StepM keeps 0 of 73 trials; the best trial's deflated Sharpe ratio reaches 0.95 in no family.
- Picking the best rule in sample does worse than a coin flip out of sample (PBO above 0.5) in: FX screen.
- 77% of trials have a positive Sharpe ratio before costs, 40% at the registered costs and 14% at three times those costs.
- The stop-loss raises the Sharpe ratio of 23 trials, lowers it for 30 and leaves 20 unchanged (the stop never fired). On the family averages, after Holm, it lowers it for Treasury butterflies (-0.20, p = 0.003).
- Before costs 96% of butterfly trials beat cash; at the registered costs 25% do. The par-bond indices are priced from the same fitted constant-maturity yields the signals use, so part of the gross butterfly profit may be curve-fitting noise that no one could trade.

**Tests per family** (H1 to H4; SPA p-values Holm-adjusted across the three families):

|  | trials | never traded | median Sharpe | best Sharpe | SPA p (Holm) | StepM survivors | BHY survivors | DSR of best | PBO |
|---|---|---|---|---|---|---|---|---|---|
| Treasury butterflies | 24 | 0 | -0.52 | 0.50 | 0.42 | 0 | 0 | 0.00 | 0.01 |
| FX short list | 42 | 0 | -0.03 | 0.35 | 1.00 | 0 | 0 | 0.42 | 0.45 |
| FX screen | 7 | 0 | -0.12 | 0.13 | 1.00 | 0 | 0 | 0.38 | 0.74 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/real_trials-dark.png"><img src="reports/pillar6/figures/real_trials.png" alt="Sharpe ratio of every trial and its stop-loss twin" width="100%"></picture>

**Stop-loss against no stop** (H6, Ledoit-Wolf test on each family's average, Holm-adjusted):

|  | Sharpe, no stop | Sharpe, stop | difference | p (Holm) | max drawdown, no stop | max drawdown, stop |
|---|---|---|---|---|---|---|
| Treasury butterflies | -1.67 | -1.87 | -0.20 | 0.003 | -7.2% | -7.3% |
| FX short list | 0.02 | 0.04 | 0.02 | 1.000 | -2.1% | -1.7% |
| FX screen | -0.06 | -0.06 | 0.01 | 1.000 | -1.5% | -1.4% |

**Share of trials with a positive Sharpe ratio at 0x to 3x the registered costs** (H5):

|  | cost x0 | cost x1 | cost x2 | cost x3 |
|---|---|---|---|---|
| Treasury butterflies | 96% | 25% | 8% | 4% |
| FX short list | 71% | 48% | 19% | 14% |
| FX screen | 43% | 43% | 43% | 43% |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/real_cumulative-dark.png"><img src="reports/pillar6/figures/real_cumulative.png" alt="Cumulative excess return of each family's average" width="100%"></picture>

Engine check: 14 trial series re-run on the loop engine; largest relative NAV gap
1.1e-14.

**First development run, kept for the record.** The first run (commit `e95a811`) built each
family's test matrix on the trading days of all three families instead of its own, against the
registered plan; the FX families got about five years of leading zero days and the
curve family a few FX-only days. It was found after
seeing the results and fixed without any other change (see Deviations in the pre-registration).
The affected tests from both runs:

|  | SPA p (Holm) | StepM survivors | PBO | stop-loss p (Holm) |
|---|---|---|---|---|
| Treasury butterflies, first run | 0.378 | 0 | 0.014 | 0.009 |
| Treasury butterflies, corrected | 0.417 | 0 | 0.014 | 0.003 |
| FX short list, first run | 1.000 | 0 | 0.515 | 1.000 |
| FX short list, corrected | 1.000 | 0 | 0.454 | 1.000 |
| FX screen, first run | 1.000 | 0 | 0.711 | 1.000 |
| FX screen, corrected | 1.000 | 0 | 0.739 | 1.000 |

### Real data: holdout A (opened once)

Holdout A runs from 2020-01-02 to 2026-12-09 (data through
2026-12-09). It was opened once, on 2026-12-25, from commit
`0357d42`, with the selections fixed by the development results. A first attempt the
same day stopped in the development re-check before any holdout statistic was computed: a few
Kalman trials differed from the committed development Sharpe ratios by more than the old
tolerance, most likely from a system maths library change. The tolerance was raised to
1e-06 in a dated Deviation (pre-registration, 2026-12-25) before this
run. In this run the largest development gap was 1.8e-08, and
4 trials were over 1e-9.

- The trial picked in each family (the best development trial, as no trial survived StepM or BHY) has a 95% interval that lies above zero in no family.
- Treasury butterflies, 2-10-30 distance: Sharpe ratio -0.10 (interval -0.85 to +0.65, includes zero).
- FX short list, AUD/CAD distance: Sharpe ratio +0.48 (interval -0.28 to +1.24, includes zero).
- FX screen, sscore static 1.25: Sharpe ratio -0.13 (interval -0.87 to +0.62, includes zero).
- Treasury butterflies, average of all trials: Sharpe ratio -4.42 (interval -5.18 to -3.66, below zero).
- FX short list, average of all trials: Sharpe ratio -0.26 (interval -1.01 to +0.49, includes zero).
- FX screen, average of all trials: Sharpe ratio -0.43 (interval -1.17 to +0.32, includes zero).
- After Holm across the three families, the stop-loss changes the family average's Sharpe ratio significantly in no family. Before the adjustment it would be significant for Treasury butterflies (-0.45, p = 0.028).

**Picked trials and family averages, without and with the stop-loss** (Lo 2002 intervals):

|  | Sharpe, no stop | 95% interval, no stop | Sharpe, stop-loss | 95% interval, stop-loss | days |
|---|---|---|---|---|---|
| Treasury butterflies: 2-10-30 distance | -0.10 | -0.85 to 0.65 | -0.21 | -0.95 to 0.54 | 1735 |
| Treasury butterflies: family average | -4.42 | -5.18 to -3.66 | -4.87 | -5.63 to -4.10 | 1735 |
| FX short list: AUD/CAD distance | 0.48 | -0.28 to 1.24 | 0.63 | -0.13 to 1.39 | 1688 |
| FX short list: family average | -0.26 | -1.01 to 0.49 | -0.24 | -0.99 to 0.50 | 1731 |
| FX screen: sscore static 1.25 | -0.13 | -0.87 to 0.62 | -0.13 | -0.87 to 0.62 | 1731 |
| FX screen: family average | -0.43 | -1.17 to 0.32 | -0.43 | -1.17 to 0.32 | 1731 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/real_holdout-dark.png"><img src="reports/pillar6/figures/real_holdout.png" alt="Holdout A Sharpe ratios with 95% intervals" width="100%"></picture>

**Stop-loss against no stop on holdout A** (H6, Ledoit-Wolf test on each family's average):

|  | difference (stop minus no stop) | p | p (Holm) |
|---|---|---|---|
| Treasury butterflies | -0.45 | 0.028 | 0.084 |
| FX short list | +0.02 | 0.922 | 1.000 |
| FX screen | +0.00 | 1.000 | 1.000 |

Holdout B is frozen with the same selections: it uses data after 2026-12-09 and opens
on or after 2027-12-01.
