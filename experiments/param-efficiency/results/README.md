# Results of param-efficiency

- `analysis.json` -- written by `mkbench analyse param-efficiency`; equal (rtol 0) to the stored
  `../historical external manuscript source (not included)/T-ML-12/raw/L/full-analysis.json` of the published run (plus `kind`, `n_nodes`, `summary`).
- `tables/` -- LaTeX tables; `tml12_hb.tex`, `tml12_hg.tex`, `tml12_superseded.tex` are byte-identical to
  the published `../historical external manuscript source (not included)/T-ML-12/tables/` after the first (`% GENERATED ...`) line.
- Raw rows of the published run are read in place from `../historical external manuscript source (not included)/T-ML-12/raw/L/full.jsonl`
  (`task_params.legacy_raw`); they move here in phase 5 of the restructure. New runs (`mkbench run`) write
  `raw/runs.jsonl`, whose records override stored ones with the same (cell, seed, step).
- `PROVENANCE-migration.json` -- what was compared during the migration (see ../MIGRATION.md).
