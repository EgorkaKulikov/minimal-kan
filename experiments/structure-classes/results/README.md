# Results of structure-classes

- `analysis.json` -- written by `mkbench analyse structure-classes` (alias E16): `structure` (= `data` of the stored
  `../../paper-ml/E16/raw/E16-structure.json`, rtol 0), `l2_seeds` (= `data` of `E16-l2-seeds.json`, rtol 0),
  `summary`.
- `tables/table-e16-{structure,mixed,l2}.tex` -- byte-identical to `../../paper-ml/E16/tables/` after the first
  (`% GENERATED ...`) line.
- The stored cells are read in place from `../../paper-ml/E16/raw/` (`task_params.legacy_structure`,
  `legacy_l2`); they move here in phase 5. New runs (`mkbench run`) write `raw/runs.jsonl`, whose records
  override stored ones.
- `PROVENANCE-migration.json` -- what was compared during the migration (see ../MIGRATION.md).
