# grant_kan: synthetic protocols of the ML paper (stream S)

Protocols (paper repository): `papers/grant-kan/paper-ml/protocols/T-ML-{3,4,6,8}.md` (r3/r4).
Pilot reports: `papers/grant-kan/paper-ml/pilots/pilot-T-ML-{3,4,6,8}.md`.

| Dir | Script | Modes |
|---|---|---|
| `common/` | `gk_targets.py` (targets on [-1,1]^d, ||f||_inf = 1, analytic f'), `gk_harness.py` (variants, training with tolerance stop + doubling, LSQ ceiling, timing, sign test / median CI / outcome rule, provenance), `gk_runner.py` (4-process pool, JSONL append, restart-safe) | — |
| `T-ML-8/` | `run_tml8_ep_et.py` | `pilot`, `plan`, `full`, `smoke`, `lsq-only` |
| `T-ML-6/` | `run_tml6_deriv.py` (+ `diag_partS_mpmath.py`, diagnostic) | `pilot`, `plan`, `full` (`--force-d` = diagnostic only) |
| `T-ML-4/` | `run_tml4_cost_n.py` | `pilot`, `plan`, `full`, `timing-pilot`, `timing` |
| `T-ML-3/` | `run_tml3_edges.py` | `pilot`, `plan`, `full` |

Run from the script directory with the minimal-kan venv, e.g.
`../../../../minimal-kan/.venv/bin/python run_tml8_ep_et.py --mode pilot --nproc 4`.
Raw data: `<id>/raw/<mode>.jsonl` (one JSON line per job: job, result, error, wall) and
`<mode>-meta.json` (commit, dirty flag, platform, torch, threads).  Timing modes must be run
alone on an idle machine (rule 6).  Full runs are started by the supervisor only.

## Amendments after the pilots (supervisor, round-log ML wave 1, stream S)

- **Reported point (all synthetic protocols).** `gk_harness.train_tol` reports the checkpoint with the
  minimal *training* RMSE over the run (`report_point = "min_train_rmse_checkpoint"`, `best_epoch`); the
  model is left in that state. Slices: `best_upto[k]` = best-training-RMSE state among checkpoints ≤ k.
  Final-epoch values are kept as `rmse_*_final`. No test information is used; same rule for every variant.
  Tests: `tests/test_grant_synth_harness.py`.
- **T-ML-6 part S.** Reference = mpmath (`T-ML-6/tml6_mpref.py`, dps 50, 3 points per interval);
  formula vs mpmath ≤ 1e-10 and autograd vs mpmath ≤ 1e-10 relative to max|∂_s ω|; central differences
  ≤ 1e-8 kept. The r3 bound autograd ≤ 1e-12 is not attainable in double at n = 20.
- **Budgets.** T-ML-4 and T-ML-6: 4.5 CPU-h each (overrun of 4–9 % measured under load accepted);
  the 1.5 × budget stop criterion is not applied to these two protocols.
