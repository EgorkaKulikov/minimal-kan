# Results of shape-estimation

- `analysis.json` -- written by `mkbench analyse shape-estimation` (alias E8): the sections of the former
  `../historical external manuscript source (not included)/E8/raw/E8-shape.json` (`grad_path`, `q1_two_stage`, `q2_joint`, `practicality`, `cost`,
  `failure_modes`) and of `../historical external manuscript source (not included)/E8/raw/E810-fixups.json` (`A_e8_aggregates`, `B_H1_multiseed`,
  `C_eval_grid`, `C_ratio_stability`, `D_layer_scan`, `E_grad_decay`), each equal at rtol 0 to the stored one,
  plus `statements` (the numbers quoted in the manuscript, computed from the rows).
- `tables/table-e8-{estimate,practicality,failure}.tex` -- byte-identical to `../historical external manuscript source (not included)/E8/tables/` after the
  first (`% GENERATED ...`) line.  Figures `fig-e8-*.pdf` are not regenerated (they stay in the former directory).
- The stored cells are read in place from `../historical external manuscript source (not included)/E8/raw/` (`task_params.legacy_raw`); they move here in
  phase 5.  New runs (`mkbench run`) write `raw/runs.jsonl`, whose records override stored ones.  The 16 stored
  rows of part B (E10 H1 multi-seed) cannot be re-run: their generating script `run_e10_anomaly.py` is missing.
- `PROVENANCE-migration.json` -- what was compared during the migration (see ../MIGRATION.md).
