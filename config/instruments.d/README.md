# Per-pillar instrument files

Each pillar adds its own series here in one file, for example `pillar7.yaml`, using the same
sections as `../instruments.yaml` (`fred:`, `public_prices:`, ...). The loader merges every
`*.yaml` file in this folder into the main file and refuses any series defined twice, so work
on different pillars never edits the same file (ADR-0090). New series still need the usual
terms check before they are added (ADR-0015, ADR-0016).
