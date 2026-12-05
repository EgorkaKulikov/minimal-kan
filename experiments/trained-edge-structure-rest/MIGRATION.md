# Migration of T-ML-3-rest to the bench (phase 3, 2026-11-11)

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Code: the protocol `tml3` of the task `synthetic-jobs` (suite `bench/src/minimal_kan_bench/suites/synthetic_tml/
tml3.py`, ported with T-ML-3, `../trained-edge-structure/MIGRATION.md`) is reused unchanged: `task_params.targets` =
the three rest targets, `task_params.batches` = [floor, L2-scaled] (the only stages `run_rest.sh` ran), own
`legacy_raw`. New: analysis kind `tml3-admission-rest` (`suites/synthetic_tml/tml3_rest.py`) = the former
`historical external manuscript source (not included)/T-ML-3-rest/admission_rest.py` verbatim (learned flag recomputed, record checks of starts / init /
chosen start, two readings of "not training", per-width shares). The former `tml3_p6.py` / `run_tml3_edges.py` of
T-ML-3-rest are byte copies of the pilot's (`historical external manuscript source (not included)/T-ML-3-rest/PROVENANCE.md`), so no other code is needed.

Records: 105 stored = floor (21) + L2-scaled (84); plan 105 nodes; every stored job is in the plan with the stored
job dict (105/105).

## Criterion 1 -- analysis of the stored raw rows: PASSED (exact)
`mkbench analyse trained-edge-structure-rest`: `results/analysis.json["admission"]` equals the published
`historical external manuscript source (not included)/T-ML-3-rest/raw/admission-rest.json` byte for byte after `json.dumps` (compare_json rtol = 0:
0 differences): 0/3 admitted (comp2d_exp 15/28, sep2d_exp 9/28, sep2d_harm 2/20), 0 diverged, 0 record issues,
pairs excluded by E_floor sep2d_harm x {EP, H}. `mkbench verify`: identical. `results/tables/{admission,floor}.md`
are new renderings (the former script printed only the JSON; `raw/floor.log` printed the E_floor list).

## Criterion 2 -- resample (9 of 105 records, ~13 min): verdicts equal; rules (3a), (3b), (3g)
`mkbench resample trained-edge-structure-rest --cells 9 --sample-seed 2 --rtol 1e-5` (log, JSON, per-job summary:
`~/.veai/temp/mkarch/3/tml3rest/resample.{log,json}`, `resample-summary.txt`): 7 L2 training jobs (B x 3, EP, H,
cheb, cubicB) and 2 E_floor rows.
- E_floor `sep2d_exp|ET` rel 2.1e-13, `comp2d_exp|cubicB` rel 9.8e-14 (within 1e-6); `excluded` flags equal.
- 7 training jobs: `learned` 7/7, `pi` 7/7, `chosen_start` 7/7, `diverged` 7/7 equal. Reported values (rule 3b,
  1e-5): rmse_test rel 4.2e-8 (B sep2d_harm 2-2-1 s2), 1.2e-5 (B sep2d_harm 2-2-1 s1), 1.8e-4 (H comp2d_exp),
  3.7e-4 (B sep2d_exp 2-5-1), 5.4e-4 (EP sep2d_exp), 1.0e-3 (cubicB sep2d_harm 2-5-1), 1.7e-2 (cheb sep2d_harm);
  rmse_train 5e-12 .. 1.8e-3. Six of seven beyond 1e-5.
- Secondary fields (not compared, rule 3b): `starts[*]` 20 values (largest: a non-chosen start of cubicB, rel 0.3),
  `rmse_train_adam_best` 5, `lbfgs_iters` 4, `lbfgs_evals` 3, `best_at` 3 (by 1 .. 17 LBFGS evaluations), per-edge
  `edges` D / amp 88 values (pi unchanged); `clip_train` of the unlearned cheb job 0 -> 5e-4 (below the 1 % limit,
  `learned` unchanged).
- Effect on the result (the 9 resampled records substituted, analysis re-run): `admission` identical byte for byte
  (0/3, the same counts and readings); `admission.md`, `floor.md` identical.

## Sensitivity check of the reported RMSE (former code, rule 3g / 3v)
Method of `../trained-edge-structure/MIGRATION.md` (script `~/.veai/temp/mkarch/3/tml3/old_one.py`, HEAD copy of the
former code, `torch.set_num_threads(1)`); runs: `~/.veai/temp/mkarch/3/tml3rest/{sens.sh, sens.jsonl}`.
Values: rmse_test, relative difference to the stored value in brackets.

| job | stored | former, stable=False | former, init x (1+2^-50) | former, stable=True | port |
|---|---|---|---|---|---|
| L2 sep2d_harm 2-2-1 B s1 | 0.4414009 | 0.4414009 (=) | 0.4413969 (9.2e-6) | -- (B: no frame) | 0.4413957 (1.2e-5) |
| L2 comp2d_exp 2-2-1 H s2 | 9.315437e-4 | 9.315437e-4 (=) | 9.316037e-4 (6.4e-5) | 9.316478e-4 (1.1e-4) | 9.317121e-4 (1.8e-4) |

Findings: the former code reproduces both stored rows bitwise (rmse_test, rmse_train, learned, chosen start), so the
setup of the port is right. A last-digit perturbation of the initial weights in the former code moves rmse_test by
9.2e-6 (B, no frame switch) and 6.4e-5 (H); for H, `stable=True` in the former code moves it by 1.1e-4 -- the same
order as the port (1.2e-5, 1.8e-4). Together with the pilot check (perturbation moves 1.6e-5 .. 0.44 for B, EP,
Chebyshev) this places the resample differences of B, EP, H, Chebyshev and cubic B at the trajectory sensitivity of
the 20000-step Adam + LBFGS training (rule 3g; for H also rule 3v(a)). No verdict, trend or table changes: the
`learned` flags of all resampled jobs (including the two learned ones at RMSE_test 8.5e-5 and 9.3e-4 -- the H job
stays below the 1e-3 threshold by 7 %, both under the stored and every perturbed value) and the admission are equal.
The port is accepted under rules (3b)/(3v)/(3g) with this record; the stored `admission-rest.json` stays the
reference.

Text consequence: precision of citation -- admission counts (2/20, 9/28, 15/28; 0 of 3, with the pilot 0 of 6) are
reproduced exactly and may be quoted as they are; individual run RMSE values of T-ML-3-rest are trajectory-sensitive
at 1e-5 .. 1e-2 (relative) and must not be quoted to more than two significant figures.

## Not changed
`historical external manuscript source (not included)/T-ML-3-rest/` (scripts, raw) is untouched (phase 5); raw rows stay in place. Protocol `tml3` and the
T-ML-3 experiment are unchanged (`tests/bench_pkg/test_trained_edge_structure.py`, `test_ep_et_transfer.py`,
`test_input_derivatives.py`: 15 passed).
