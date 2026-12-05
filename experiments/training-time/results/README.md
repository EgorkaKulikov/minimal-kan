# Results of training-time

- `analysis.json`: written by `mkbench analyse training-time` (alias E14). `runs.<run>.{m1,m2,m3}` holds the
  former summaries for each stored run (`c61f005`, `rerun2-tdef`, `rerun2-t1`). The M1 summaries `t`, `warm`,
  `eta`, `vs_ctrl`, `sign` and `n_coef` are recomputed from the stored replicate times and equal the stored
  ones at rtol 0. The c61f005 file has no stored `sign`, so its sign test is computed here. M2 and M3 are as
  stored. `ranges.<run>` holds the quantities quoted in the text (eta medians, sign-test counts and p, the
  Chebyshev speed-up to tolerance, the cells where a tolerance is unreachable). `summary` has one line per run.
- `tables/table-e14-timing.tex`: tab:e14-timing and tab:e14-tolerance from `table_run: c61f005`. After the
  first line (`% GENERATED ...`) the file is byte-identical to `../historical external manuscript source (not included)/E14/tables/table-e14-timing.tex`.
  The stored table was made from the first run (c61f005), not from the rerun2 files (see ../MIGRATION.md).
- The stored runs are read in place (`task_params.runs`) and move here in phase 5. A stored run is never
  re-measured by `mkbench run`. A new run needs a new entry `runs.<name>: null`.
- `PROVENANCE-migration.json`: what was compared during the migration.
