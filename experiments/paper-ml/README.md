# Experiments of the ML paper

One directory per experiment of *Kolmogorov–Arnold networks with minimal-spline edges: matching the edge
space to the target*: `T-ML-*` (protocols frozen before the full runs, copied to [`protocols/`](protocols/))
and `E*` (experiments of the first
study of the layer used by the paper). What each experiment measures, how to run it and how to rebuild the
tables: [docs/reproduce-paper-ml.md](../../docs/reproduce-paper-ml.md); tables and figures from the stored
raw data: `python tools/reproduce_paper.py --list`.

| Dir | Contents |
|---|---|
| `common/` | `gk_targets.py` (targets on [-1,1]^d, ‖f‖∞ = 1, analytic f'), `gk_harness.py` (variants, training with tolerance stop and doubling, LSQ ceiling, timing, sign test / median CI / outcome rule, provenance), `gk_runner.py` (process pool, JSONL append, restart-safe); `common*.py` (helpers of the E experiments) |
| `paper_gen/` | LaTeX generators of the paper tables and figures |
| `protocols/` | copy of the protocols of the T-ML experiments (Russian; index `protocols/source/README.md`) |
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
Timing modes must run alone on a machine without other heavy load. The protocols are copied to
`protocols/`; pilot reports and round logs are kept with the manuscript, not in this repository. The
amendments below are recorded here because they change what the scripts report.

## Amendments after the pilots (supervisor, round-log ML wave 1, stream S)

- **Reported point (all synthetic protocols).** `gk_harness.train_tol` reports the checkpoint with the
  minimal *training* RMSE over the run (`report_point = "min_train_rmse_checkpoint"`, `best_epoch`); the
  model is left in that state. Slices: `best_upto[k]` = best-training-RMSE state among checkpoints ≤ k.
  Final-epoch values are kept as `rmse_*_final`. The selection rule itself uses training RMSE only and is
  the same for every variant. **Exception:** `train_tol` stops at `stop_tol` (default 1e-12) by the
  `metric` RMSE, and the default is `metric="test"`. In T-ML-8 this test-RMSE stop ended 118 of 460 full
  runs and 62 of 280 controls, so the checkpoints available for the reported point depended on test data;
  the effect was measured (`T-ML-8/raw/analysis.json`, `deviations.note_stop`: with a uniform cut
  "best up to 20000" no cell median changes, max rel. 4.4e-10, verdicts unaffected). The default is kept
  so that the published runs reproduce; new protocols should pass `metric="train"`.
  Tests: `tests/experiments/test_synth_harness_reported_point.py`.
- **T-ML-6 part S.** Reference = mpmath (`T-ML-6/tml6_mpref.py`, dps 50, 3 points per interval);
  formula vs mpmath ≤ 1e-10 and autograd vs mpmath ≤ 1e-10 relative to max|∂_s ω|; central differences
  ≤ 1e-8 kept. The r3 bound autograd ≤ 1e-12 is not attainable in double at n = 20.
- **Budgets.** T-ML-4 (archived in `archive/experiments/grant_kan/T-ML-4/`) and T-ML-6: 4.5 CPU-h each (overrun of 4–9 % measured under load accepted);
  the 1.5 × budget stop criterion is not applied to these two protocols.

## Composition of the comparisons

The main parameter and cost comparison (T-ML-12, T-ML-12L, T-ML-12c) uses as rivals only the bases of
the bench implemented in this repository (`src/minimal_kan/bench/grant_bench/modeL12_cfg.py`,
`METHODS`): `B` (quadratic B-splines), cubic B-splines, Chebyshev, Fourier, periodic Fourier, Gaussian
RBF. There is no MLP, no library KAN (efficient-kan, FastKAN) and no control with the same basis inside
MLP activations. An MLP rival appears only in T-ML-13, as the "naive" variant without hyperparameter
tuning. Planned for the next protocols: a tuned MLP, a library KAN at a fixed version, and the
same-basis-in-MLP control.

## Raw data

The raw results of the published runs (`*/raw/`, about 85 MB across `experiments/`) are kept in git so
that every analysis reruns from the repository alone; the history is not rewritten. Checksums:
[`../DATA-MANIFEST.sha256`](../DATA-MANIFEST.sha256) (`python tools/data_manifest.py --check`). Raw
data of future runs are to be published outside git (Zenodo or similar) with their sha256 in the
manifest. Logs (`*.log`, `*.nohup`, `*.bak`) of new runs are ignored by git.

Run journals (`*.log`, `*.nohup`, `*.out`, `*.err`) and backups (`*.bak*`) were removed from git on 2026-11-11; they remain in the history up to the tag `pre-arch-2026-11`.
