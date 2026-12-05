# Migration of EC2t, EX2t -> experiments/kan2-step-time

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Former source: `experiments/kan2/scripts/ec2_timing.py`, `ex2_timing.py` (measurement), `summarize_ec2.py`
(time columns, H-EC2a), `summarize_ex.py` + `ex_sum_lib.t_col` (EX2 t_tol column); stored runs
`experiments/kan2/raw/EC2t-{f2e2,ET15,EP27,P1k2,P2m2}.json`, `EX2-timing.json` (+ `EX2-timing.stamp.json`), read in place.

Status: **migrated (criterion 1 only: timing experiment)**. Suite `timing_e` (blocks `ec2t-step`, `ex2t-step`,
analysis kind `kan2-step-time`), commit 54ee041. A re-measurement is not ported: the blocks refuse to run
(`NotImplementedError`), `mkbench run` never overwrites the stored runs.

## Criterion 1: analysis of the stored raw data

`mkbench analyse kan2-step-time` on the 56 stored variant records (45 EC2-t, 11 EX2-t):
- medians of the stored repeats equal the stored `med_t_adam` / `med_t_lbfgs` / `med_t_eval` of all 56 variants
  exactly (max rel 0); the H-EC2a ratios equal the stored `H_EC2a` of P1k2 / P2m2 exactly;
- `results/tables/EC2t-columns.txt`: for all 45 variant lines the time columns (`t_tol_med | Adam step ms
  med[q1,q3] /B | LBFGS eval ms /B`) are byte-identical to the tails of the former `raw/EC2-summary.txt` lines; the
  H-EC2a block (4 lines) is verbatim; verdict **H-EC2a REFUTED** (P1k2 1.228, P2m2 1.183 > 1.10) -- unchanged;
- `results/tables/EX2t-columns.txt`: the pairwise-tau line is verbatim from `raw/EX-summary.txt`, the t_tol outcome of
  each of the 12 cells and the column counts {'LOSS': 9, 'PARITY': 3} are identical;
- stored t_tol (s_adam t_A + k_L t_L) recomputed from the stored training records + stored medians: 45 EC2 variants
  checked (counts and every per-seed value, max rel 0); 11 EX2 variants (max rel 0).
Test `tests/bench_pkg/test_kan2_step_time.py` (rtol 1e-12, atol 1e-14: medians / ratios are recomputed).

## Non-time quantities

Recomputed with the new nets (suite kan2_compare_e `_nets.build`, init seed 1, 1 thread, 23 persistent LBFGS calls,
script `~/.veai/temp/mkarch/4/kan2t/evals.py`): LBFGS function evaluations per call of the 20 measured repeats
equal the stored `func_evals` in 4 / 4 cells (f2e2 interp, f2e2 CB3, P1k2 spec, P1k2 B); n_params 12 / 12 / 48 / 48
= stored EC2 records. EX2-t stores no non-time field (the EX2 checkpoints are training data of kan2_compare_e).

## Criterion 2: resample

none (timing experiment; times are never compared).

## Decision

Migrated. The training parts are separate: EC2 -> `edge-training-stability` (kan2_compare_e reads the same EC2t
files for its EC2-summary.txt), EX2 -> kan2_compare_e (EX1+EX2+EC4).

## Text consequence (new-kan2, manuscript not edited)

None: sec1 / sec8 "Step time" / sec9 ratios 1.18–1.23 ([2,R,1]) and 1.93–2.99 ([1,1]) and H-EC2a REFUTED are
reproduced; sec8 tab:C-damped row "time to tolerance" 0 / 3 / 9 and the paragraph numbers 0.712 vs 0.245 ms (×2.9),
1600 vs 1500 Adam steps (×1.07) are reproduced from the stored EX2-t run and the stored EX2 checkpoints. The other rows
of tab:C-damped (E, N_tol) belong to the EX2 training part (kan2_compare_e). Note: these times are one machine's
measurement (macOS arm64, 1 thread); a rerun elsewhere changes them, the ratios are what the text quotes.
