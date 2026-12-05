# ADR-0016: credit every publisher; replace EONIA, drop SOFR and the French collector

- **Date:** 2026-12-05
- **Status:** accepted

## Context
A sanity check of every source by its original publisher (FRED release sources, 2026-12-05):
the Federal Reserve Board, the St. Louis Fed, EIA and BLS (U.S. government, public domain), the
ECB, the Bank of England, the OECD, the New York Fed, and the U.S. Treasury. Their terms:

- ECB: free reuse of public ESCB statistics with the source quoted ("Source: ECB statistics."),
  but not of third-party data published by the ECB without the originator's permission. EONIA
  was administered by a private benchmark body, so it falls under that exception.
- New York Fed (SOFR): use allowed with a set notice and disclaimer; SOFR was collected but
  never used.
- OECD: CC BY 4.0, cite "OECD (year), Title, URL".
- Bank of England: Open Government Licence v3.0 with a set statement.
- Kenneth French library: a copyright notice and no licence, and scripted downloads are blocked.

## Options considered
| Option | For | Against |
|---|---|---|
| Replace EONIA with the OECD euro area call money rate before €STR; drop SOFR and the French collector; credit every publisher in the README (chosen) | Every series has a clear, open basis; nothing unused carries obligations | EUR carry before Oct 2019 is monthly, like the other OECD currencies |
| Keep EONIA and SOFR with notices | Daily EUR history | EONIA's originator terms are unclear; SOFR adds a notice for nothing |

## Decision
`IRSTCI01EZM156N` (OECD, monthly) until 30 Sep 2019, then €STR; `EONIARATE` and `SOFR` removed
from the config; `collectors/french.py` removed; README "Data sources and terms" lists every
publisher with its terms and the required statements. A test keeps EONIA and SOFR out.

## Consequences
- 32 FRED series and the Treasury curves; all U.S. government, ECB (€STR), Bank of England or
  OECD data, each credited.
