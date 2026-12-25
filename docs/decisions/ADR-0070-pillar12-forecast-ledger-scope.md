# ADR-0070: Pillar 12 scope: a public, append-only forecast ledger

- **Date:** 2026-12-25
- **Status:** accepted (owner decisions agreed with the coordinator on 2026-12-25); one open
  question for the owner, below

## Context
The roadmap row for Pillar 12 is "forecast ledger and calibration": log dated probabilistic
forecasts when they are made, never edit them, and score them when the outcome is known. The
repo already has things that look like forecasts:
- Pillar 11 makes 1, 5 and 22-day variance forecasts for FX and Treasury returns.
- Pillar 9 (VaR and ES) and Pillar 13 (regime probabilities) will make more.
- Pillars 4, 6 and 7 have tagged pre-registrations with forward holdouts that open once, on a
  fixed date (for example Pillar 7 not before 2029-01-01, Pillar 4 holdout B not before
  2027-12-01). Scoring their signals month by month would open those holdouts piece by piece.

Macro targets such as CPI are revised after release, and git history can in principle be
rewritten, so both the outcome and the logging time need care.

## Options considered
**What goes in the ledger**
| Option | For | Against |
|---|---|---|
| Machine forecasts first (P11 now, P9 and P13 later, holdout signals sealed); the owner's calls optional (chosen) | No weekly cost to the owner; a large scored sample quickly | Less personal than human calls |
| The owner's weekly calls only | Personal track record | About 20 minutes a week; a small sample |
| Both from day one | Most complete | Most effort |

**Proof of logging time**
| Option | For | Against |
|---|---|---|
| Hash-chained JSONL, committed by the coordinator's weekly command, pushed, tagged monthly (chosen) | Simple; any edit breaks the chain visibly; GitHub holds the pushed heads | Relies on GitHub's record of pushes, not an independent timestamp |
| A scheduled GitHub Action computes and commits the forecasts | Strongest timestamp | The data pipeline would have to run in CI with a FRED key as a secret |
| Chain plus an external timestamp service | Extra proof | Extra tooling for little gain now |

**Which value settles an outcome**
| Option | For | Against |
|---|---|---|
| The first-published value, read from the raw store, with the snapshot hash in the record (chosen) | Matches what was knowable; a revision can never flip a score already counted; uses data we already keep (ADR-0003) | "First published" means first seen by our downloads, an upper bound on the release time |
| The latest revised value | Simplest | A call can flip after it was scored |
| ALFRED vintages | Exact release values | Needs a terms check and a new collector; left for later |

**Scores**
| Option | For | Against |
|---|---|---|
| Brier with CORP reliability diagrams and the MCB, DSC, UNC split; log score, PIT and Berkowitz for distributions; pinball and FZ0 for quantiles and VaR/ES; own code (chosen) | A proper score for every forecast type in the repo; CORP diagrams are stable on small samples | More code to test |
| Brier and a binned reliability chart only | Quick | Binned diagrams change with the bin choice and are unstable on small samples |

## Decision
1. The ledger is one append-only JSONL file in the repo, hash-chained (format in ADR-0071),
   written only by the coordinator's weekly logging command and pushed; the coordinator tags
   the head monthly. The owner's calls, if made, go in the same public ledger and stay there.
2. Machine forecasts come first: Pillar 11 variance forecasts once the logging command exists,
   Pillar 9 and Pillar 13 once their own pre-registrations are tagged.
3. **Sealed holdout signals are never resolved or scored before their opening dates.** Signals
   from Pillars 4, 6 and 7 may be logged as sealed entries (record and hash, no outcome) with
   the opening date from their own pre-registration in `opens_on`. The ledger refuses to
   resolve them before that date, and scoring skips them, through one shared guard
   (`ledger.ensure_open`). No existing pre-registration changes.
4. Outcomes settle on the first-published value with the raw snapshot's hash in the record.
5. Scores are the proper scores listed above, in our own code. `scoringrules` may be used as a
   test-only cross-check if the coordinator adds it as a dev dependency.
6. Steps 12.1 (ledger core) and 12.2 (scores) run on synthetic data only. Nothing is written to
   the public ledger and no real forecast is scored in these steps.

## Open question for the owner (not decided here)
**Does this ADR also serve as Pillar 12's pre-registration?** The repo rule is no real-data
statistic before a merged, tagged pre-registration, and Pillar 12 will publish real-data
calibration scores. Two ways:
- (A) A separate Pillar 12 pre-registration (step 12.4) that fixes which forecasts are scored,
  the metrics, the minimum sample and when the first write-up is read. Tagged
  `pillar12-preregistration` by the coordinator after your approval. The worker's
  recommendation: it costs one short document and keeps the rule the same for every pillar.
- (B) This ADR serves as the pre-registration. Faster, but it does not fix the sample size or
  reading date, so it is weaker.

Either way, re-scoring Pillar 11's already published forecasts would be a new real-data
analysis and needs its own registration.

## Consequences
- Scoring code can only reach a resolution through the ledger, so the sealed rule holds there
  too.
- Holdout strategies get no forward-versus-backtest comparison before their opening dates. The
  early calibration write-up uses forecasts that sit in no holdout.
- The chain shows edits, reordering and insertions on its own; cutting entries off the end
  is only caught against a head hash recorded elsewhere (a pushed commit or a monthly tag).
- Changing any of these needs a new ADR.
