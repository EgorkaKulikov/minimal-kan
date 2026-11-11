# Results of kan2-step-time

- `analysis.json`: written by `mkbench analyse kan2-step-time` (aliases EC2t, EX2t) from the stored runs
  `../../kan2/raw/EC2t-*.json` and `../../kan2/raw/EX2-timing.json` (read in place) plus the stored EC2 / EX2
  training records (non-time inputs of t_tol only).
- `tables/EC2t-columns.txt`: time columns of the former `raw/EC2-summary.txt` (byte-identical tails) and the
  H-EC2a block; `tables/EX2t-columns.txt`: the t_tol column of the former `raw/EX-summary.txt`.
- `PROVENANCE-migration.json`: what was compared during the migration.
