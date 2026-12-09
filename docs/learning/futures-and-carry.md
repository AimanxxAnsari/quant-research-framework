# Futures, rolling and carry

A plain guide to the ideas behind Pillar 3, with the formula for each and the test in this
repository that checks it.

## 1. A futures contract has an end date

A futures contract fixes a price today for delivery in a given month. It stops trading on its
last trading day, set by the exchange's rules. For NYMEX crude (CL) that is 3 business days
before the 25th of the month before delivery (4 if the 25th is not a business day); for natural
gas (NG) it is the 3rd last business day of the month before delivery.

Check: `tests/test_futures_calendar.py` reproduces real expiries, including May 2020 crude (21
April 2020, the day before its price went negative), a Christmas case and a Good Friday case.

## 2. Rolling: one position, many contracts

To hold "crude" for years you hold the front contract and, before it expires, sell it and buy
the next one. The P&L you actually earn is the change in the contract you held:

$$\text{pnl}_t = F_{c_{t-1}}(t) - F_{c_{t-1}}(t-1),$$

where $c_{t-1}$ is the contract held at yesterday's close. On a roll day that is the old
contract's change; afterwards, the new one's.

## 3. Joining prices: three ways, three purposes

Placing contract prices one after another (the unadjusted series) creates a jump at every
roll: the gap between the new and the old contract. Nobody earns that jump.

- **Panama (additive):** add every later roll gap to earlier prices. Price changes then equal
  P&L per contract exactly, but early values can go below zero.
- **Ratio (multiplicative):** multiply earlier prices by every later roll ratio. Returns are
  exact and prices stay positive, but price differences no longer equal P&L.
- **Return index:** chain the held contract's daily returns from 1.

Use Panama for P&L, ratio or the return index for returns, and the unadjusted series only for
display. Check: `reconcile` in `futures/roll.py`; on the simulated market the Panama change
equals summed P&L exactly and the ratio series matches the return index to about 1e-14.

## 4. Carry: what the curve slope tells you

If storing the commodity is the alternative to buying a later contract, two contracts on the
same curve satisfy the cost-of-carry relation

$$F_2 = F_1\,e^{(r - y)(\tau_2 - \tau_1)},$$

with $r$ the interest rate and $y$ the **net convenience yield**: the benefit of having the
physical commodity on hand, minus storage costs. Solving,

$$y = r - \frac{\ln(F_2/F_1)}{\tau_2 - \tau_1}, \qquad \text{roll yield} = -\frac{\ln(F_2/F_1)}{\tau_2 - \tau_1}.$$

A downward-sloping curve (**backwardation**) means a high convenience yield and a positive roll
yield: rolling sells the dear near contract and buys the cheaper later one. An upward slope
(**contango**) is the reverse.

**Theory of storage** (Kaldor, Working): when inventories are low, having the commodity now is
worth more, so convenience yield is high and the curve backwardated. Check: on the simulated
market log inventory regressed on convenience yield has a clearly negative slope.

## 5. The Schwartz-Smith model

The log spot price is a short-term deviation plus a long-term level (plus a season):

$$\ln S_t = \chi_t + \xi_t + s(t), \quad d\chi_t = -\kappa\chi_t\,dt + \sigma_\chi dZ_\chi, \quad d\xi_t = \mu_\xi\,dt + \sigma_\xi dZ_\xi.$$

Shocks to $\chi$ die away at speed $\kappa$; shocks to $\xi$ are permanent. Futures prices are
log-linear in the two factors:

$$\ln F(t,T) = e^{-\kappa\tau}\chi_t + \xi_t + A(\tau) + s(T).$$

Far-dated contracts ignore $\chi$ (its loading $e^{-\kappa\tau}$ is near zero), so the long end of
the curve moves with $\xi$ and the short end with both. Checks: a risk-neutral Monte Carlo of the
spot at delivery averages to the futures price; one spread inverts exactly for $\chi$.

## 6. Estimating hidden factors: the Kalman filter

Neither factor is observed. The model is linear and Gaussian in the factors, so the Kalman
filter gives the exact likelihood of observed futures prices; maximising it estimates the
parameters, and the curvature of the likelihood gives standard errors.

What the simulation shows: volatilities and the speed of mean reversion are pinned down well,
while the real-world drift $\mu_\xi$ and the short-term risk premium $\lambda_\chi$ stay imprecise
even with 15 years of weekly data. Schwartz and Smith (2000) found the same on real crude oil.
Drifts need long samples, whatever the model.

## 7. Positioning and inventories

The CFTC's Commitments of Traders report splits open interest into producers and merchants,
swap dealers, managed money and others; each side sums to open interest (a quality check in
this repository). EIA publishes weekly crude stocks and gas storage. Both are released days after
the date they describe, so a study must use publication dates (`access.released`) to avoid
looking ahead. The pre-registered test here found no detectable response of managed money to
inventory surprises.

## References
- Schwartz, E. and Smith, J. (2000). Short-term variations and long-term dynamics in commodity
  prices. Management Science 46(7).
- Gorton, G., Hayashi, F. and Rouwenhorst, K. G. (2013). The fundamentals of commodity futures
  returns. Review of Finance 17(1).
- Kaldor, N. (1939). Speculation and economic stability. Review of Economic Studies 7(1).
- Working, H. (1949). The theory of price of storage. American Economic Review 39(6).
