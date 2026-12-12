# Documentation index

| Folder | Contents |
|---|---|
| [`projects/`](projects/) | Write-ups per pillar in short-paper form |
| [`design/`](design/) | Design docs: purpose, interfaces, invariants, edge cases, test plan |
| [`decisions/`](decisions/) | Decision records (ADRs), including rejected options |
| [`devlog/`](devlog/) | Dated session logs: what was done, bugs (symptom -> cause -> fix), next steps; parallel workers add their stream name (`YYYY-MM-DD-<stream>.md`) |
| [`learning/`](learning/) | Concept notes |
| [`interview/`](interview/) | Pitch, walkthrough, likely questions, things to rebuild from scratch |

Docs are written in the same session as the code; dates match git history; accepted decisions are
superseded by new ADRs rather than edited.

Several Claude sessions work on the repo in parallel; the rules are in [`../CLAUDE.md`](../CLAUDE.md) (ADR-0090).
