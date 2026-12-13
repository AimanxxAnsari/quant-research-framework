# Trend, carry and cross-sectional momentum (Pillar 7)

Package: `src/quant_research/trend/`. Decisions: [ADR-0030](../decisions/ADR-0030-pillar7-design.md).

## Purpose
Test the classic carry and trend premia on public data across portfolios, which Pillar 4's
single-asset timing rules did not do:

- **FX carry**: currency portfolios ranked on interest differentials (Lustig, Roussanov and
  Verdelhan 2011), plus the dollar factor.
- **Bond carry and roll-down**: across the Treasury curve (Koijen, Moskowitz, Pedersen and
  Vrugt 2018).
- **The forward-premium regression** (Fama 1984).
- **Momentum**:
  - cross-sectional currency momentum (Menkhoff, Sarno, Schmeling and Schrimpf 2012);
  - a volatility-scaled trend portfolio across all 16 series (Moskowitz, Ooi and Pedersen 2012).

Every estimator is first checked on simulated markets with known answers (ADR-0006). No
real-data statistic is computed before the Pillar 7 pre-registration is merged and tagged.

## Universe and data (no new sources)
- **FX:** 9 currencies against USD (FRED H.10 fixing, USD per unit of foreign currency, one
  value a day). Their short rates follow ADR-0008, ADR-0016:
  - daily for USD, GBP, and EUR from 1 Oct 2019;
  - monthly OECD averages otherwise.
- **Bonds:** the 7 par-bond total-return indices (ADR-0017), and the constant-maturity yield
  curve from 3 months to 30 years for carry and roll-down.

## Timing
- **Decisions** are made at each month end: the last date of the month in the market's
  calendar.
- **Targets** are held until the next decision. The engine re-trades to the target every day
  (ADR-0009), so a monthly strategy also makes small drift trades. At 1 bp a side this costs
  little, and it is stated, not hidden.
- **What a signal may know at a decision on date t:**
  - a rate from a daily source: its value on t;
  - a rate from a monthly source: the previous month's average. The average for the current
    month is published weeks after the month ends (ADR-0008).

  `carry.known_rate` applies this date by date, so the EUR splice switches from lagged monthly
  to same-day daily on 1 Oct 2019.

## Modules
| Module | Role |
|---|---|
| `calendar.py` | Month-end decision dates; holding decisions until the next one |
| `carry.py` | Rates known at a decision; interest differentials; the forward premium under covered interest parity |
| `portfolios.py` | Tercile (top and bottom third, equal weights, dollar-neutral), rank and equal weights |
| `momentum.py` | Trailing returns at decisions; EWMA volatility; volatility-scaled time-series momentum weights |
| `bonds.py` | Yield interpolation, par-bond duration, carry and roll-down |
| `fama.py` | The forward-premium regression with Newey-West errors and a test of beta = 1 |
| `simulate.py` | Markets with a known carry premium, known trend persistence and a known curve |
| `strategies.py` | The portfolios as backtest strategies (`CarryPortfolio`, `BondCarryPortfolio`, `MomentumPortfolio`, `TrendPortfolio`) and the daily excess-return index; decision dates fixed from the full calendar so the look-ahead check sees the same month ends; the yield curve is cut at the market's last date so the check covers it too |
| `evaluate.py` | Monthly excess returns between decision fills; the pre-registered Newey-West mean test and lag rule |

Studies:
- `studies/pillar7_fx.py` (`qrf study pillar7-fx`: H1 and H2);
- `studies/pillar7_bonds.py` (`qrf study pillar7-bonds`: H3);
- `studies/pillar7_momentum.py` (`qrf study pillar7-momentum`: H4a and H4b);
- `studies/pillar7_common.py` (pre-registered dates, monthly returns between fills, cost and
  sub-period variants);
- `studies/pillar7_report.py` (the README section and charts, from the saved results only).

Curve interpolation skips missing points and never extrapolates, so the 2-year roll-down
needs the 3-month yield (from September 1981).

## Definitions
- **Currency excess return** over a month, holding one unit of foreign currency funded in USD:
  $rx_{t+1} = \Delta q_{t+1} + (i^*_t - i_t)\,\tau$. Here $q$ is the log USD price of the
  currency and $\tau$ the year fraction of the holding period.
- **Forward premium** under covered interest parity, per month:
  $fp_t = (i_t - i^*_t)\,\tau$, which is the forward discount of the currency. The approximation
  has failed since 2008 (Du, Tepper and Verdelhan 2018), and every result says so.
- **Fama regression:** $\Delta q_{t+1} = a + b\,fp_t + e_{t+1}$. Uncovered interest parity
  means $b = 1$; the forward-premium puzzle is $b < 1$, often $b < 0$.
- **Pooled Fama regression** (`fama.pooled_fama`): currency fixed effects, and Driscoll-Kraay
  errors. With $\tilde x, \tilde y$ demeaned within currency, $\hat b = \sum \tilde x \tilde y /
  \sum \tilde x^2$, and with $h_t = \sum_i \tilde x_{it} \hat e_{it}$,
  $\widehat{\operatorname{Var}}(\hat b) = \big(\sum_{|l| \le L} (1 - \tfrac{|l|}{L+1}) \sum_t h_t h_{t-l}\big) / (\sum \tilde x^2)^2$.
  On one currency this equals statsmodels' Newey-West exactly (tested).
- **Terciles:** with $n$ currencies priced at a decision, $k = \lfloor n/3 \rfloor$. The top $k$
  by signal get $+1/k$ and the bottom $k$ get $-1/k$. Zero net USD exposure, gross 2.
- **Rank weights:** $w_i \propto \text{rank}_i - \overline{\text{rank}}$, scaled so the longs
  sum to 1 and the shorts to $-1$ (Asness, Moskowitz and Pedersen 2013).
- **Volatility-scaled trend** (Moskowitz, Ooi and Pedersen 2012): the weight on asset $i$ is
  $w_i = \operatorname{sign}(r_{i,t-12:t}) \cdot \sigma^\* / (N\hat\sigma_{i,t})$, with
  $\hat\sigma$ an exponentially weighted volatility of daily returns (centre of mass 60 days,
  annualised over 261 days) and $\sigma^\* = 40\%$.
- **Bond carry and roll-down** for maturity $n$ over horizon $h$ (Koijen et al. 2018), if the
  curve stays where it is:
  $C_n = (y_n - r_f)\,h + D_{n-h}\,(y_n - y_{n-h})$.
  - $D$ is the duration of what the bond becomes after $h$.
  - It is exact for continuously compounded zero-coupon bonds ($D = n - h$), and a first-order
    approximation for par bonds.

## Test plan (offline, synthetic)
- **Carry market:** the Fama regression recovers a known $b$. The tercile carry portfolio
  earns $(1-b)\,\tau\,(\bar d_{\text{top}} - \bar d_{\text{bottom}})$ on average, within its
  error.
- **Trend market** (persistent drifts):
  - time-series and cross-sectional momentum earn a positive premium;
  - with no persistence they earn none, within error;
  - volatility scaling hits its target.
- **Static curve:** carry and roll-down equal the realised excess return of zero-coupon bonds
  exactly, and of par bonds to first order.
- **Look-ahead:** every signal at a decision is unchanged when later data are removed
  (`lookahead.check_no_lookahead`).
