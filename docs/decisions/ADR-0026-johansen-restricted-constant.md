# ADR-0026: Johansen test with a restricted constant, our own implementation

- **Date:** 2026-12-11
- **Status:** accepted

## Context
Pillar 6 screens pairs and small baskets with the Johansen trace test. The obvious route is
statsmodels' `coint_johansen(det_order=0)`. On unrelated driftless random walks it called 12%
of pairs cointegrated at a nominal 5%, at 500, 1,000 and 2,000 days alike. It also raised
complex-to-real cast warnings.

A textbook reduced-rank regression reproduces statsmodels' trace statistics exactly, so the
code is right. The problem is the case: `det_order=0` leaves the constant unrestricted, and its
critical values (MacKinnon, Haug and Michelis 1999) assume the levels trend. Exchange rates and
yields have no such trend, so the restricted-constant case (Johansen's H1*(r), constant inside
the cointegrating relation) is the one that fits, and statsmodels does not offer it.

## Options considered
| Option | For | Against |
|---|---|---|
| Own implementation, restricted constant by default (chosen) | Right null for driftless series; real symmetric eigen solve, no complex casts; about 6% false positives | Critical values to maintain (four rows) |
| statsmodels `det_order=0` | No code | 12% false positives on driftless data |
| statsmodels `det_order=-1` (no constant) | No code | Forces the spread mean to zero; wrong for any pair with a level gap |
| Simulate our own critical table | No external table | More code and run time for numbers that are published |

## Decision
`pairs.screen.johansen` solves the generalised symmetric eigenproblem with scipy. The default
`constant="restricted"` uses Osterwald-Lenum (1992) Table 1* for up to four series; a test
simulates the null and checks the 95% values for two and three series within 6%.
`constant="unrestricted"` is kept, uses the MacKinnon-Haug-Michelis values, and a test checks it
matches statsmodels exactly.

## Consequences
- False positives on driftless walks: 6.3% at 250 days and 6.5% at 1,000 days (2,000 pairs
  each), against 11.9% and 12.0% for statsmodels' default. Still a little above 5%: finite
  samples run above the asymptotic table.
- Johansen gives a rank decision, not a p-value, so multiple-testing corrections in the study
  use Engle-Granger p-values; Johansen is the check for baskets of three or four series.
- Baskets of more than four series need a longer table first.
