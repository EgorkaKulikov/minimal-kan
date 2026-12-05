# Results of identity-cost-depth

- `analysis.json` -- written by `mkbench analyse identity-cost-depth` (alias E5b): `identity` (part 1: table,
  orders, exponents, C, practical n), `depth` (= the stored `../historical external manuscript source (not included)/E5b/raw/E5b-depth.json`, rtol 0),
  `gain` (G per L and trend), `summary`.
- `tables/table-E5b-identity.tex` -- byte-identical to `../historical external manuscript source (not included)/E5/tables/table-E5b-identity.tex` after
  the first (`% GENERATED ...`) line.
- `reference/legacy-identity-oldcode.json` -- part 1 values of the former code (published frames and stable frames); the
  former run stored no JSON for part 1 (see ../MIGRATION.md).
- Part 2 is read in place from `../historical external manuscript source (not included)/E5b/raw/E5b-depth.json` (`task_params.legacy_depth`); it moves here
  in phase 5. New runs (`mkbench run`) write `raw/runs.jsonl`, whose records override stored ones.
- `PROVENANCE-migration.json` -- what was compared during the migration.
