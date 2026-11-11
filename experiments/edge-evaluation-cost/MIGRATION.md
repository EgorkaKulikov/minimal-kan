# Migration of T-ML-12c -> experiments/edge-evaluation-cost
Former source: `experiments/paper-ml/T-ML-12c/{plan12c,compute12c,time12c,analyse12c}.py, paper-ml/paper_gen/gen_tml12c.py (raw: raw/time12c.jsonl; tables: tables/tml12c_{cost,curves}.tex)`.
## Criterion 1: analysis of the stored raw data
`mkbench analyse edge-evaluation-cost` on the stored run (`task_params.runs.p4` = former
`paper-ml/T-ML-12c/raw/time12c.jsonl`, 3712 rows: 1:f64 1579 rows in 80/80 blocks, 4:f64 1658 rows in 80/80 blocks,
1:f32 475 rows in 55/80 blocks (incomplete), 4:f32 not started) with the plan built from
`param-efficiency/results/analysis.json` and the T-ML-12 raw file gives:
- `results/analysis.json` equal to the former `raw/analyse12c.json` at **rtol 0** (every leaf; only the
  added keys `kind`, `summary`, `experiment` are new). The analysis recomputes ratios, medians, sign-method
  CIs and p from the stored per-layer minima, so the test compares at rtol 1e-12 (CI: Linux x86).
- `tables/tml12c_cost.tex` and `tables/tml12c_curves.tex` **byte-identical** after the `% GENERATED` line
  to `paper-ml/T-ML-12c/tables/` (which equal the manuscript's `generated/` copies, `cmp`).
- Verdicts unchanged: HC-train win 12/0, median r 11.97, CI [2.03, 42.58]; HC-inf win 12/0, 13.79,
  [1.88, 43.22]; p 4.9e-4; eps_H = 1e-5; descriptive 1e-3: 8/4 and 9/3, difference not established;
  HC-B 0/12 (median 0.479 / 0.500); K* (upper bounds) Chebyshev 32, Fourier 16, RBF 32; noisy class-C
  blocks 0/12; sensitivity cpu_min / median: same outcomes.
- The plan (`t12c-plan` record: 322 P_eps cells, modal phi_hat families, 48 cell + 32 curve blocks) built by
  the new code equals the former `plan12c.plan_p3(False)` exactly (JSON equality); every stored row matches
  its plan block (kind, target, eps, d_in, layer key, roles) and its stored `ops` / `mem` (0 mismatches).
- The figure `tml12c_curves.pdf` is not redrawn (the former generator drew it from the medians; it is not
  a table and the manuscript reads the stored PDF).
## Criterion 2: resample
none

Timing experiment: only criterion 1 is a migration criterion (brief, rule 4(2)); times are never
compared. Non-time sample instead of a resample: all 80 blocks of the main mode 1:f64 re-built and run once
(reps 1, t0 0, no warm-up, no noise rule; ~2 min): `metrics.layers` (method, family, shape, K, d_in, roles,
ops, mem) equal to the stored rows at rtol 0 (80/80 blocks, 0 diffs). Layers new vs former construction
(seed 0, 274 distinct layers with K <= 400, 256 random inputs): number of trainable parameters equal in
274/274; outputs rel <= 4.9e-14 for every layer except `bspl3_effkan` (external efficient-kan), whose
outputs differ at rel 4e-5 **between two runs of the former code itself** (non-deterministic in the
library, not a port defect). The timed-layer accuracy itself (P_eps, RMSE) is not re-measured here: it is
the param-efficiency result, read from its stored analysis (criterion 1 of param-efficiency).

## Rules applied
- Rule 3a/3g: not needed -- the analysis reproduces at rtol 0.
- Layers ported to minimal_kan.{basis,baselines}: phi_hat = fused sparse layer on basis.MinimalSplineBasis (stable LocalTrig/LocalHyp frames; values agree with the former core basis to <= 5e-14 rel); cheb_vec = baselines.cheb_vec_layer (ChebyshevBasis method='trig', input_map='tanh': the ChebyKAN space on the real line, not the [-1, 1] Chebyshev of param-efficiency -- as before); cheb_loop / fourier / rbf = baselines.cheb_layer / fourier_layer / rbf_layer; bspl*_s = baselines.SparseBSplineLayer; phi_hat_lib = minimal_kan.nn.KANLayer.
- mkbench run simplification: a noisy block is retried max_tries times within its cell; the former second round (re-queue at the end of the mode) is not reproduced (stored rows of round 2 are read as stored). Any new run is a new entry `runs.<name>: null`.
- Shared bench code: timing_e/_task.py reads `.jsonl` stored runs (one line, own suite).

## Decision
Migrated (criterion 1 exact; timing experiment, no resample of times).

## Text consequence
none -- every number quoted in sec6-r2-global.tex (12.0 [2.0, 42.6], 13.8 [1.9, 43.2], 8/12 1.23 [0.95, 1.58], 9/12 1.14 [0.85, 1.54], 21-81 / 26-78, 1.55-3.3 / 1.6-2.0, K* <= 32 / 16, 0/12 0.48) and both generated tables are reproduced unchanged.
