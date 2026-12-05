# Results of lsq-accuracy-ceiling

- `analysis.json` -- written by `mkbench analyse lsq-accuracy-ceiling` (alias E0); its keys `ns`, `targets`,
  `gamma0`, `kappa0`, `matrix`, `gamma_scan`, `gate_log`, `diag_ok` equal the stored
  `../historical external manuscript source (not included)/E0/raw/E0-matrix.json` with rtol = 0 (plus `gains`, `summary` and bookkeeping keys).
- `tables/` -- `table-E0-matrix.tex`, `table-E0-diagonal.tex`, `table-E0-gamma-window.tex`: byte-identical to
  the published `../historical external manuscript source (not included)/E0/tables/` after the first (`% GENERATED ...`) line.
- The stored cells are read in place from `../historical external manuscript source (not included)/E0/raw/E0-matrix.json` (`task_params.legacy_raw`);
  they move here in phase 5. New runs (`mkbench run`) write `raw/runs.jsonl`, whose records override stored
  ones with the same (cell, seed, step).
- `PROVENANCE-migration.json` -- what was compared during the migration (see ../MIGRATION.md).
