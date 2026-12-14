# Working on this repo with several Claude sessions

The project is finished by one **coordinator** session and a few **worker** sessions running at
the same time (ADR-0090). These rules keep parallel work from colliding. They add to, and never
replace, the owner's own global instructions.

## Roles
- **Coordinator:** runs in the main checkout on `main`. Merges worker pull requests once CI is
  green and it has reviewed the diff. Never merges a pre-registration without the owner's
  explicit approval. Owns the shared files listed below and is the only session that runs
  `qrf refresh` (writes the warehouse).
- **Worker:** one pillar per session, in its own worktree (`claude --worktree <stream>`), on
  branches named `<stream>/<topic>`. Reads its stream brief in the owner's private notes folder
  before doing anything, and updates that brief's status section at the end of each step.
  Workers **never merge pull requests and never create or push tags**, even when the owner
  approves something in the worker's session: they record the approval in the PR and the
  coordinator merges and tags.

## Who owns what
| Path | Owner |
|---|---|
| `src/quant_research/<package>/`, `tests/test_<package>_*.py`, `reports/pillar<N>/`, `docs/projects/pillar-<N>/`, `docs/design/<topic>.md`, `config/instruments.d/pillar<N>.yaml` | the worker for that pillar |
| Studies: `src/quant_research/studies/pillar<N>*.py` with a `STUDY_NAME` (found automatically, no shared list) | the worker for that pillar |
| README: only between `<!-- PILLAR<N>-SECTION:START -->` and `:END` | the worker for that pillar |
| README intro, findings summary and roadmap; `docs/design/README.md`; `docs/README.md`; `config/instruments.yaml`; `config/sources.yaml`; `pyproject.toml`; `uv.lock`; `.github/` | coordinator |

A worker that needs a shared file changed (a new dependency, a data source, a roadmap update)
says so in its pull request description; the coordinator makes the change.

## Numbering and logs
- **ADR numbers are reserved in blocks:** Pillar 6 0027 to 0029, Pillar 7 0030 to 0039,
  Pillar 9 0040 to 0049, Pillar 10 0050 to 0059, Pillar 11 0060 to 0069, Pillar 12 0070 to 0079,
  Pillar 13 0080 to 0089, coordinator 0090 to 0099.
- **Devlogs:** workers write `docs/devlog/YYYY-MM-DD-<stream>.md`; the coordinator writes
  `docs/devlog/YYYY-MM-DD.md`.

## Data
- Every worktree reads the coordinator's warehouse through `QRF_DATA_DIR` in `.env` (copied in
  by `.worktreeinclude`). Access is read-only (`data/access.py`). Workers never run
  `qrf refresh`, `qrf fetch` or `qrf build`.
- New series go in `config/instruments.d/pillar<N>.yaml` after the usual terms check
  (public data only, ADR-0015); the coordinator then refreshes.
- **No real-data statistic for a study before its pre-registration is merged and tagged.**
  Simulation, known-answer tests and date ranges are fine.

## Stacked pull requests
Prefer branching from `main`. If a PR has to build on another open PR, say so in its
description. The coordinator points the upper PR at `main` **before** merging the lower one
(merging with branch deletion otherwise makes GitHub close the upper PR), then merges `main`
into the upper branch without force-pushing. After a merge, workers `git fetch` and continue
from the updated remote branch; never force-push a branch the coordinator has touched.

## Before opening a pull request
1. `git fetch && git rebase origin/main`.
2. `uv run pre-commit run --all-files` and `uv run pytest -q` pass.
3. Every chart rendered in light and dark and checked for overlaps; README text generated from
   results, no hand-typed numbers.
4. The description lists what you would still flag as a strict reviewer, and any shared-file
   change you need from the coordinator.
5. Never stage the owner's private notes folders or `.env`; the hygiene hook checks.
