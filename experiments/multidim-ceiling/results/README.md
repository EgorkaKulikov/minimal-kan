# Results of multidim-ceiling

- `analysis.json` -- written by `mkbench analyse multidim-ceiling` (alias E5); its `results` equal the stored
  `../historical external manuscript source (not included)/E5/raw/E5-multidim.json` with rtol = 0, plus `separation` (part 4 verdicts), `spread`
  (part 5), `summary` and bookkeeping keys.
- `tables/` -- `table-E5-ceiling.tex`, `table-E5-gain.tex`: byte-identical to the published
  `../historical external manuscript source (not included)/E5/tables/` after the first (`% GENERATED ...`) line.
- The stored cells are read in place from `../historical external manuscript source (not included)/E5/raw/E5-multidim.json` (`task_params.legacy_raw`);
  they move here in phase 5. New runs (`mkbench run`) write `raw/runs.jsonl`, whose records override stored
  ones with the same (cell, seed, step).
- `PROVENANCE-migration.json` -- what was compared during the migration (see ../MIGRATION.md).
