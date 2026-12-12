# ADR-0090: Several Claude sessions in parallel, one coordinator

- **Date:** 2026-12-12
- **Status:** accepted

## Context
Pillars 6 to 13 remain. Most are independent enough to build at the same time, but parallel
branches in this repo collided on a few shared files: the list of studies in `cli.py`, the one
instrument config, the README, the decision index, devlogs named by date and sequential ADR
numbers. Sessions also share one local warehouse.

## Options considered
| Option | For | Against |
|---|---|---|
| Coordinator plus workers in worktrees, after a setup change that removes shared edit points (chosen) | Parallel PRs rarely conflict; one place merges and refreshes data | One plumbing PR first |
| Workers in worktrees, conflicts fixed on rebase | No setup | Every PR edits the same lines; ADR numbers clash |
| One session, sequential | Simplest | Slowest |
| Workers merging their own PRs | No bottleneck | Shared files drift; no single reviewer |

## Decision
- **Roles:** a coordinator in the main checkout owns `main`, merges worker PRs once CI is green
  and it has reviewed them (pre-registrations need the owner's approval), refreshes data and
  owns shared files. Three workers at a time, each in a `claude --worktree` worktree, one
  pillar each.
- **No shared lists:** studies declare `STUDY_NAME` and are found by `studies/registry.py`
  (names read from source, no imports); series live in `config/instruments.d/pillar<N>.yaml`,
  merged by `Settings.instruments()`, which refuses duplicates; future packages are already in
  the strict mypy list; README sections have one hidden marker pair per pillar.
- **Numbering:** ADR blocks per pillar; devlogs named `YYYY-MM-DD-<stream>.md` for workers.
- **Data:** worktrees read the main warehouse through `QRF_DATA_DIR`; `.worktreeinclude`
  copies the git-ignored `.env`; only the coordinator writes the warehouse.
- **Coordination state** (stream briefs, status, handoffs) lives in the owner's private notes,
  outside the repo. Rules for sessions are in the repo's `CLAUDE.md`.

## Consequences
- ADR numbers are no longer in date order across pillars; each block is in order.
- The coordinator is a bottleneck for shared files; workers ask for those changes in their PRs.
- `qrf study` choices come from the source files, so a study that forgets `STUDY_NAME` simply
  does not appear; a test lists the expected names.
