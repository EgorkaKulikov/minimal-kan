# Results of basis-stability

- `analysis.json` -- written by `mkbench analyse basis-stability` (alias E15): `stability` (= the stored
  `../historical external manuscript source (not included)/E15/raw/E15-stability.json`, rtol 0), `scale` (= `E15-scale.json`, rtol 0), `summary`.
- `tables/table-e15-{stability,shift,scale,range}.tex` -- byte-identical to `../historical external manuscript source (not included)/E15/tables/` after the
  first (`% GENERATED ...`) line.
- The stored rows are read in place from `../historical external manuscript source (not included)/E15/raw/` (`task_params.legacy_stability`,
  `legacy_scale`); they move here in phase 5. New runs (`mkbench run`) write `raw/runs.jsonl`, whose records
  override stored ones -- a fresh run on `minimal_kan.basis` changes tab:e15-range, -stability, -shift (see
  ../MIGRATION.md; author's decision pending).
- `PROVENANCE-migration.json` -- what was compared during the migration.
