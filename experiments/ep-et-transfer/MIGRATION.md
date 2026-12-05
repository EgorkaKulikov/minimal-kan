# Migration of T-ML-8 to the bench (phase 3, 2026-11-11)

Code: suite `bench/src/minimal_kan_bench/suites/synthetic_tml/` -- task `synthetic-jobs` (protocol `tml8`: job
plan, worker, two-stage RQ2, LSQ parts ported from `historical external manuscript source (not included)/T-ML-8/run_tml8_ep_et.py` and
`historical external manuscript source (not included)/common/gk_{harness,targets,runner}.py`), analysis kind `tml8` (ported from `analyse_tml8.py`).
Networks on `minimal_kan.nn` / `minimal_kan.baselines`, training `minimal_kan_bench.training.train`.
The suite is generic for the synthetic training protocols (T-ML-3, T-ML-3-rest, T-ML-6 will add their
protocols); only `tml8` is registered now. Old code is not imported by the new path.

## Legacy stop on TEST data (explicit)
The published runs stopped training when the **test** RMSE reached 1e-12 (former `gk_harness.train_tol`,
`metric="test"` by default): 118 of the 460 training runs of `full` (RQ2 jobs excluded) and 62 of the 280
controls ended by that rule (checked on the stored rows: `epochs_to["1e-12"]` set <=> stopped before the cap).
To reproduce the published numbers `config.yaml` sets `stop.metric: test` with `stop.legacy_stop_on_test: true`
and `task_params.legacy_stop_on_test: true`; without both the bench refuses to stop on test data.
The reported point itself is not affected (minimal TRAINING loss, amendment P-A). Future runs: stop on
validation (`PROTOCOL.md`, "Future runs").

## Criterion 1 -- analysis of the stored raw rows: PASSED (exact)
`mkbench analyse T-ML-8` on the 772 stored records (490 `full` + 280 `controls` jobs + 2 LSQ parts, read in place
via `task_params.legacy_raw`):
- `results/analysis.json["analysis"]` equals the published `historical external manuscript source (not included)/T-ML-8/raw/analysis.json` with rtol = 0
  (`compare_json`: 0 differences; the wrapper adds `kind`, `experiment`, `n_records`, `summary`);
- `results/tables/tab_tml8.tex` is byte-identical after the first line to the table of the manuscript
  (`historical external manuscript table source (not included)`, 2026-10-21);
- `mkbench verify T-ML-8`: identical. The job plan of the task equals the stored jobs (772 / 772 ids, job dicts).

## Criterion 2 -- resample: NOT MET at rel 1e-6 on secondary fields; reported values and verdicts unchanged
`mkbench resample ep-et-transfer --cells 40 --sample-seed 2026` (40 jobs of 772, every family, both batches,
K1-K3, RQ2-RQ4, controls; ~10 min) plus four chosen jobs (both LSQ parts, two EP RQ2 jobs); timing ignored.
- **Bitwise equal:** all Chebyshev and cubic-B jobs (12 of 40) and one ET RQ2 job; stop epochs (`stopped_at`) equal in every resampled training job.
- **Reported values** (`rmse_test`, `rmse_train` at the minimal-training-loss checkpoint, `G`): within 1e-6 for
  every value above 1e-12 except one RQ2 job (EP, delta = +5 %, seed 4: rmse_test 1.82130e-7 vs 1.82130e-7,
  rel 2.2e-6; G 328.3293 vs 328.3300); at machine level (<= 1e-12) up to rel 0.22
  (K3 f_EP EP n = 40 seed 4: 4.19e-13 vs 3.25e-13). LSQ parts: 18 values differ, all <= 4.5e-16 (K1 in-space
  errors, machine zero); every other LSQ value within 1e-6.
- **Beyond 1e-6 (secondary fields), 26 of 40 jobs (B, T, H, EP, ET, TET):** `best_epoch`, `best_upto.*`,
  `rmse_*_final`, `rmse_test_at_cap` -- the late part of the 20000-epoch Adam trajectory (after the reported
  minimum), e.g. CTRL mixed B n = 10 seed 4: final rmse_test 1.63e-3 vs 4.97e-4 (late Adam spikes, the reason
  of amendment P-A); reported rmse_test 4.9742e-4 in both.
- **Effect on the result** (the 43 re-computed records substituted into the 772 stored ones, analysis re-run):
  aggregate verdicts identical (RQ1 transfers, criteria 4/4; RQ2 partially; RQ3 transfers; RQ4 descriptive);
  `tab_tml8.tex` identical; 6 analysis numbers differ beyond 1e-6: K1 lsq_max (3.1e-16 -> 4.5e-16, 4.6e-16 ->
  3.0e-16), K3 EP training median at n = 40 (4.19e-13 -> 3.81e-13), RQ4 own median at n = 20 / ratio / median
  (rel 1.2e-5) -- all at machine-level errors (< 1e-12), where the protocol forms no ratios (rule 7).

### Cause (verified, not adjusted)
- The former code is deterministic: `run_tml8_ep_et.worker` (current tree) on four differing jobs reproduces the
  stored rows exactly (rmse_test, best_epoch, rmse_test_final, rmse_test_at_cap).
- The new minimal-spline columns (kernel formulas of `minimal_kan.basis`) differ from the former core chain
  formulas by rounding: forward pass at initialisation max diff 1.0e-16..1.4e-16 for B, T, H, EP, ET; 400 Adam
  steps rel 1e-15 (`~/.veai/temp/mkarch/3/D/parity1.py`). Chebyshev and cubic B-splines use the same code paths
  and are bitwise equal. Over 20000 Adam steps at lr 1e-2 the rounding-level difference grows along the
  trajectory; the minimum of the training loss is stable, the late trajectory (spikes) is not.
- Not a rank-deficient LSQ design (point (3)): it is the sensitivity of long Adam trajectories to rounding.

### Fixes made in the suite (bugs of the half-finished port, not tuning)
- LSQ parts crashed for `cheb` / `cubicB` (`EdgeKANLayer.bases` is None): `edge_features` / `set_first_coef` now
  test `bases is not None`. After the fix the cheb / B LSQ values equal the stored ones (rel <= 1e-12).
- RQ2 grid candidate EP (p, q) = (4, 8): the library's numeric Wronskian check (|W|min <= 1e-12 |W|max on the
  extended grid; W = -pq(q-p)e^{-(p+q)t} never vanishes) refused it; the former core built it. `model_for` builds
  that network with `check=False` (same basis); the selected shapes of the resampled EP RQ2 jobs equal the stored.

### Decision needed (author)
Accept the migration of T-ML-8 with the outcome-level criterion (reported values within 1e-6 above 1e-12 except
one RQ2 value at 2.2e-6, same stop epochs, same verdicts and table), or require bit-level reproduction of the
training trajectories, which needs the former core chain formulas for the minimal-spline columns.

## Not changed
`historical external manuscript source (not included)/T-ML-8/` (scripts, raw, PROVENANCE) is untouched (phase 5); raw rows stay in place.

## Author's decision (2026-11-11)

For experiments with training, reported quantities (those that enter the tables and analysis.json) are compared
at rel 1e-5 with the same verdicts; secondary late-trajectory fields (`*_final`, `best_epoch`, `best_upto`,
`rmse_test_at_cap`) are not compared, only listed. Under this rule T-ML-8 passes: the one reported value beyond
1e-6 (RQ2 EP delta=+5% seed 4, rel 2.2e-6) is within 1e-5, aggregate verdicts and tab_tml8.tex are unchanged.
Values below the absolute threshold 1e-12 are compared by outcomes and verdicts (machine-level noise).
