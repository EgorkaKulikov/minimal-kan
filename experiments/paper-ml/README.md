# Experiments of the ML paper

One directory per experiment of *Kolmogorov–Arnold networks with minimal-spline edges: matching the edge
space to the target*: `T-ML-*` (protocols frozen before the full runs) and `E*` (experiments of the first
study of the layer used by the paper). What each experiment measures, how to run it and how to rebuild the
tables: [docs/reproduce-paper-ml.md](../../docs/reproduce-paper-ml.md); tables and figures from the stored
raw data: `python tools/reproduce_paper.py --list`.

| Dir | Contents |
|---|---|
| `common/` | `gk_targets.py` (targets on [-1,1]^d, ‖f‖∞ = 1, analytic f'), `gk_harness.py` (variants, training with tolerance stop and doubling, LSQ ceiling, timing, sign test / median CI / outcome rule, provenance), `gk_runner.py` (process pool, JSONL append, restart-safe); `common*.py` (helpers of the E experiments) |
| `paper_gen/` | LaTeX generators of the paper tables and figures |
| `T-ML-3/`, `T-ML-3-rest/` | structure of trained edges (admission ladder) |
| `T-ML-6/` | derivatives with respect to the input |
| `T-ML-8/` | space selected from data (EP/ET); one layer of mixed families |
| `T-ML-10/` | baselines of the bench (pykan, efficient-kan) |
| `T-ML-11/` | calendar inputs in long-term forecasting (needs `tools/setup_tslib.sh`) |
| `T-ML-12/` | parameters to a given accuracy; error near kinks and peaks (T-ML-12L) |
| `T-ML-12c/` | evaluation cost at equal accuracy (timing) |
| `T-ML-13/` | sequences of tasks without stored data |
| `E0`, `E4`, `E5`, `E5b`, `E8`, `E12`–`E16` | `scripts/`, `raw/`, `tables/`, `figures/` of the earlier experiments |

Run the scripts from the repository root, e.g.
`.venv/bin/python experiments/paper-ml/T-ML-8/run_tml8_ep_et.py --mode pilot --nproc 4`.
Raw data: `<id>/raw/<mode>.jsonl` (one JSON line per job) and a provenance record per full run.
Timing modes must run alone on a machine without other heavy load. The protocols, pilot reports and
round logs are kept with the manuscript, not in this repository; the amendments below are recorded here
because they change what the scripts report.

## Amendments after the pilots (supervisor, round-log ML wave 1, stream S)

- **Reported point (all synthetic protocols).** `gk_harness.train_tol` reports the checkpoint with the
  minimal *training* RMSE over the run (`report_point = "min_train_rmse_checkpoint"`, `best_epoch`); the
  model is left in that state. Slices: `best_upto[k]` = best-training-RMSE state among checkpoints ≤ k.
  Final-epoch values are kept as `rmse_*_final`. No test information is used; same rule for every variant.
  Tests: `tests/experiments/test_synth_harness_reported_point.py`.
- **T-ML-6 part S.** Reference = mpmath (`T-ML-6/tml6_mpref.py`, dps 50, 3 points per interval);
  formula vs mpmath ≤ 1e-10 and autograd vs mpmath ≤ 1e-10 relative to max|∂_s ω|; central differences
  ≤ 1e-8 kept. The r3 bound autograd ≤ 1e-12 is not attainable in double at n = 20.
- **Budgets.** T-ML-4 (archived in `archive/experiments/grant_kan/T-ML-4/`) and T-ML-6: 4.5 CPU-h each (overrun of 4–9 % measured under load accepted);
  the 1.5 × budget stop criterion is not applied to these two protocols.
