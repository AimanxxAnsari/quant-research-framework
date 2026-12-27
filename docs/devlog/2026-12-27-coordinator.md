# 2026-12-27 (coordinator): round 5

## Done
- Pillar 12: pre-registration #58 approved by the owner and tagged `pillar12-preregistration`;
  first `qrf ledger log` committed (#59): 96 forecasts, chain verified in CI.
- Pillar 10: real-data study #60 merged and tagged `pillar10-full-history`. Run 1 crashed in the
  descriptive curve fits after the headline files were written; run 2 reused them
  (`headline_reused: true`). Checked that run 2 only added new files.
- Pillar 9: real-data study #61 merged. One run, complete, no deviation.
- Pillar 13: first run crashed (a rule with no variance) before writing anything; the owner chose
  to report such tests as not computable with p = 1 (dated deviation). Re-run merged in #62.
  A post-run bug in four descriptive three-state columns of metrics.csv was found; the owner chose
  a full re-run, which is in progress.
- README findings and roadmap rows 9, 10, 12 and 13; write-up links.
- About text and topics pushed for quant-pricing-engine and quant-microstructure-lab.
