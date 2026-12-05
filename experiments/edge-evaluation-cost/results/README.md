# Results of edge-evaluation-cost

- `analysis.json`: written by `mkbench analyse edge-evaluation-cost` (alias T-ML-12c) from the stored run
  `p4` (former `../historical external manuscript source (not included)/T-ML-12c/raw/time12c.jsonl`, 3712 rows, read in place) and the plan built from
  `../../param-efficiency/results/analysis.json` + the T-ML-12 raw file. Same schema as the former
  `analyse12c.json` (plus `kind`, `summary`, `experiment`); equal to it at rtol 0 on this machine.
- `tables/tml12c_cost.tex` (tab:cost, tab:cost-cells), `tables/tml12c_curves.tex` (fig:cost caption with K*):
  byte-identical after the `% GENERATED` line to `../historical external manuscript source (not included)/T-ML-12c/tables/` and to the manuscript's
  `generated/` copies. The figure PDF `tml12c_curves.pdf` is not redrawn by `mkbench analyse`.
- `PROVENANCE-migration.json`: what was compared during the migration.
