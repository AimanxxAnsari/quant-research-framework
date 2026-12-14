# Pairs and relative value: the ideas behind Pillar 6

Written so each method can be rebuilt on a whiteboard. The code is in `quant_research.pairs`;
the real-data study is described in `docs/projects/pillar-6/PREREGISTRATION.md`.

## The bet
Two prices that move together can drift apart for a while. A pairs trade goes long the cheap
one and short the rich one, betting the gap closes. It is market-neutral by design: the
benchmark is cash, not the market. Everything below is a way to answer three questions:
which pairs, how much of each leg, and when to trade.

## Which pairs
- **Distance (Gatev, Goetzmann and Rouwenhorst 2006).** Normalise both prices to start at the
  same point and pick the pairs with the smallest sum of squared differences. No model, just
  "these two have tracked each other".
- **Engle-Granger.** Regress log y on log x (y = a + b x + e) and test whether the residual e
  is stationary (ADF test with MacKinnon critical values). The ordering matters: y on x and x
  on y give different answers. Taking the smaller p-value of the two orderings is biased.
- **Johansen.** A test on the system of both prices at once, giving the number of
  cointegrating relations (rank 0, 1 or 2). With exchange rates and yields there is no drift,
  so the constant belongs inside the relation ("restricted constant"); the unrestricted
  version rejects too often on driftless data.
- **Screening many pairs** means many tests: 36 currency pairs at 5% each would let about
  two random pairs through every time. Holm's correction keeps the chance of any false pick
  at 5%.

## How much of each leg
- **Static hedge ratio:** b from the formation-window regression, fixed while trading.
- **Kalman hedge ratio:** treat (a, b) as a random walk and update them every day from the
  prediction error. The noise levels come from maximum likelihood. It adapts when the
  relation drifts, but also chases noise. The ratio used on day t is the prediction from data
  up to t - 1.
- **Sizing:** +1 means long y and short b x. Weights p / (1 + |b|) and -p b / (1 + |b|) put a
  gross notional of 1 on the pair.

## When to trade
- **Distance rule:** open when the gap is more than 2 formation-window standard deviations from
  its mean, close when it crosses the mean.
- **OU s-score (Avellaneda and Lee 2010).** Fit an AR(1), X_t = c + phi X_{t-1} + e, on the last
  60 days. Then the mean is m = c / (1 - phi), the half-life is ln(1/2) / ln(phi), and the
  equilibrium spread is sigma_eq = sigma / sqrt(1 - phi^2). The s-score s = (X - m) / sigma_eq
  says how many equilibrium spreads the gap is from its mean. Open beyond 1.25 (or 2.0),
  close inside 0.5, and skip pairs whose half-life is over 30 days.
- **Copula (Liew and Wu 2013).** Model the joint behaviour of the two daily returns with a
  copula (Gaussian, Student t, Clayton, Gumbel or Frank, chosen by AIC). The conditional
  probabilities P(U <= u | V = v) and P(V <= v | U = u) say whether today's move in y is
  unusual given x. Open when one is below 5% (or 10%) and the other above 95% (90%).
- **Stop-loss.** Close when the spread has moved 4 standard units further against the trade,
  and wait for the rule's own exit before trading that direction again. The study runs every
  rule with and without it, because a stop can help (cut a broken pair) or hurt (sell a
  mean-reversion trade at its worst point).

## Curve butterflies
A Treasury butterfly trades the middle of the curve (the belly) against the two ends (the
wings). With daily yield changes, the first two principal components are level and slope.
Choosing wing weights so the position has no exposure to either leaves only the curvature:
b = w . y with the belly weight 1. To turn yield weights into bond positions, divide by each
bond's modified duration, because a bond with duration D loses about D x dy per unit held.
For a par bond with semi-annual coupons, D = (1 - (1 + y/2)^(-2M)) / y.

## Why the honest answer is probably "no"
- Pairs profits in equities shrank sharply after the early 2000s (Do and Faff 2010).
- Short windows give tests little power, and the half-life filter is weak (simulations in this
  pillar).
- Trying 73 rules and settings and reporting the best would find something by luck. Hansen's
  SPA test, Romano-Wolf StepM, the deflated Sharpe ratio and the probability of backtest
  overfitting all correct for that search, and the holdout periods were never used to design
  anything.

## Comparing two Sharpe ratios (Ledoit and Wolf 2008)
The Sharpe ratio difference is a smooth function of four averages (mean and mean square of
each return series), so the delta method gives its standard error. Daily returns are
autocorrelated and fat-tailed, so the test studentises the difference and bootstraps it with
circular blocks of 10 days. Two identical series give p = 1; on independent normal data the
standard error matches sqrt((2 + SR_a^2 / 2 + SR_b^2 / 2) / T).
