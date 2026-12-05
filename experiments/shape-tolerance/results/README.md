# Results of shape-tolerance

- `analysis.json` -- written by `mkbench analyse shape-tolerance` (alias E4): `shape`, `tolerance`,
  `tolerance_lower`, `two_regimes`, `init` (each equal, rtol 0, to the stored `../historical external manuscript source (not included)/E4/raw/e4-shape.json`,
  `e4-tolerance.json`, `e4-tolerance-lower.json`, `e4-two-regimes.json`, `e4b-init.json`) and `summary`.
- `tables/table-e4-{detune,width,tolerance,two-regimes}.tex`, `tables/table-e4b-init.tex` -- byte-identical to
  `../historical external manuscript source (not included)/E4/tables/` after the first (`% GENERATED ...`) line.
- The stored cells are read in place from `../historical external manuscript source (not included)/E4/raw/` (`task_params.legacy_raw`); they move here in
  phase 5. New runs (`mkbench run`) write `raw/runs.jsonl`, whose records override stored ones.
- `PROVENANCE-migration.json` -- what was compared during the migration (see ../MIGRATION.md).
