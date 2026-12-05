# Migration of T-ML-10 -> experiments/equal-budget-baselines

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.
Former source: `experiments/paper-ml/T-ML-10/scripts/{run_pilot.py, analyse_pilot.py, check_n5_rbf.py} (code states afa269c / a9be61b)`.
## Criterion 1: analysis of the stored raw data
`mkbench analyse equal-budget-baselines` on the stored rows (`historical external manuscript source (not included)/T-ML-10/raw/pilot.jsonl` 768 rows,
`pilot_timings.json` 16, `n5_rbf.jsonl` 320; read in place) reproduces the stored `pilot_summary.json` and
`n5_rbf_summary.json` with **0 differences at rtol 0** (`compare_json`; all keys, ranking order, ties). The former
directory has no stored tables; `results/tables/pilot-ranking.md` is the Markdown printed by `analyse_pilot.py`.
Plan of the config = stored rows (1104 jobs). Sizes and P_act of every stored row and P_model of all 244 feasible
pilot configurations (seed 101) equal the former records (test `test_parameter_matching_equals_former`).
## Criterion 2: resample
| part | jobs | values beyond 1e-5 (RMSE_val at 2000 and 10000) | max_rel |
|---|---|---|---|
| pilot phi_hat a1 (val 2000 / 10000) | 48 | 53 | 0.996 |
| pilot phi_hat comp2d_harm | 48 | 48 | 0.73 |
| pilot B a1 | 48 | 51 | 0.993 |
| pilot B comp2d_harm | 48 | 49 | 0.82 |
| pilot rivals (6 methods x 2 cells x 2 jobs) | 24 | 0 | 0 |
| N5 RBF-KAN (LN on / off) | 10 | 0 | 0 |

Sample (`resample_drv.py`, sample seed 2026, 3 workers, 1466 s on a machine with load ~13): all 192 pilot jobs of
phi_hat and B, 2 random jobs per rival x cell (24), 4 infeasible_P rows, 10 random N5 jobs, all 16 timing rows --
246 records. Bit-for-bit equal (rel 0): the 24 rival jobs (pykan, efficient-kan, RBF, Chebyshev, Fourier, MLP; every
field), the 10 N5 jobs (every field incl. best_epoch_k, rmse_*_final), status of the 4 infeasible rows, size / P_act
/ status of the 16 timing rows (s/epoch not compared). phi_hat and B: RMSE after 2000 epochs within 1e-5 in 182 of
192 jobs per field; RMSE after 10000 epochs beyond 1e-5 in 191-192 of 192 (max rel 0.997) -> rule 3g below.

Effect on the analysis (fresh rows substituted, `eval_resample.py`): status counts, 0 divergences, 0 non-finite
unchanged; the p3 criterion passes for the same 2 of 16 (cell, method) pairs (mlp, rbf on comp2d_harm), all_pass
False -> False, so the p5 decision "cap 10000 for all methods" is unchanged; N5: best configuration 11 in both
arms, the whole order and val_best identical. **Four rows of pilot-ranking change** (cfg@2000 / cfg@10000, ratio):
a1 B 1/7, 9.108 -> 1/8, 8.610; a1 phi_hat 3/4, 9.591 -> 3/13, 14.891; comp2d_harm B 5/0, 1.198 -> 5/12, 1.398;
comp2d_harm phi_hat 14/2, 2.224 -> 14/10, 1.222 (all four fail the 10 % criterion before and after).

## Rules applied
- 3v (part, T/H frames): the former loop with the current core and make_generating(stable=False) reproduces the stored rows exactly; with stable=True the RMSE after 2000 epochs moves by 2.1e-9 (H, kappa 2) and 8.4e-9 (T, gamma 3), the same as the new path (2.1e-9, 8.3e-9); ET (no switch) 0. Not sufficient alone: the 10000-epoch values move far more.
- 3g (trajectory sensitivity): B has no stable switch; old/new rel. difference of RMSE_val after k epochs, a1 B cfg 5 seed 101: 0 (k=1), 1.7e-16 (10), 2.9e-16 (100), 3.7e-15 (500), 7.4e-14 (1000), 2.3e-10 (2000), 0.65 (5000); a1 B cfg 14 seed 103: 0, 0, 3.1e-16, 3.0e-15, 2.3e-13, 2.9e-12, 2.9e-12, 0.98 (10000); phi_hat B-family cfg 0: 2.3e-16 (100) ... 4.7e-8 (2000), 0.90 (5000). The former code with weights x(1+2^-50) moves the same values by 0.50-0.98 (table below).
- 3g, sensitivity_check verdict 'port defect' is caused by one job (a1 phi_hat H kappa=2 seed 103: perturbation shift 9.1e-3 vs port 0.98): the same job with eps = 2^-52, 2^-51, 2^-49, 2^-48 moves by 0.97, 0.85, 0.99, 0.18 -- the 2^-50 shift was small by chance; read as chaotic.
- 3b: secondary fields (best_epoch_k, rmse_*_final) exist only in N5 and are equal there; wall_s / s_per_epoch not compared (timing).
- 3a, 3 (machine level, rank-deficient): not applicable (no values below 1e-12, no least squares).
- Selection uses validation RMSE only; the test split is never evaluated in the pilot / N5 loops (checked in _jobs.py).

## Sensitivity check (rule 3g, perturbation 8.88e-16)
| job | stored | old | old_perturbed | new | rel_perturbation | rel_port |
|---|---|---|---|---|---|---|
| a1/100/phi_hat/cfg 0/seed 101 | 0.000447 | 0.000447 | 0.000223 | 1.6e-05 | 0.502 | 0.964 |
| a1/100/phi_hat/cfg 3/seed 102 | 5.87e-05 | 5.87e-05 | 2.42e-07 | 2.36e-07 | 0.996 | 0.996 |
| a1/100/phi_hat/cfg 7/seed 103 | 1.88e-06 | 1.88e-06 | 1.86e-06 | 0.000111 | 0.00913 | 0.983 |
| a1/100/phi_hat/cfg 14/seed 101 | 1.31e-06 | 1.31e-06 | 2.05e-06 | 1.75e-05 | 0.362 | 0.925 |
| a1/100/B/cfg 5/seed 101 | 4.48e-05 | 4.48e-05 | 0.000318 | 4.5e-05 | 0.859 | 0.00409 |
| a1/100/B/cfg 14/seed 103 | 0.000117 | 0.000117 | 2.46e-06 | 2.54e-06 | 0.979 | 0.978 |
| a1/100/pykan/cfg 4/seed 101 | 4.56e-06 | 4.56e-06 | 0.000982 | 4.56e-06 | 0.995 | 0 |
| a1/100/effkan/cfg 14/seed 102 | 7.29e-05 | 7.29e-05 | 5.64e-06 | 7.29e-05 | 0.923 | 0 |

Verdict: **port defect**.

## Decision
Status: **ported (rule 3g)**. Verdicts unchanged: the p3 criterion per (cell, method), all_pass, the p5 decision
"cap 10000 for all methods", N5 best configuration, order and val_best. Four rows of the pilot ranking table
(`pilot-ranking.md`, not used in the manuscript) change when built from fresh runs, because single 10000-epoch Adam
trajectories of minimal-spline edges are chaotic: the former code with a 2^-50 start moves the same values alike,
and for B (no stable switch) the old/new difference grows from ~1e-16 along the trajectory. By the task instruction
(stop only when a verdict/table changes WITHOUT a 3v/3g explanation) the experiment is not stopped; the change is
listed here for the author. `results/analysis.json` keeps the stored values (criterion 1).

## Text consequence
Manuscript (paper ML): none -- T-ML-10 is not cited; the equality of the efficient-kan / pykan adapters
(sec5-protocol.tex:36, supp-body.tex:47, 493-494) is a property of the code and the rival jobs reproduce bit for bit.
Protocol text: `T-ML-10-p5.md` quotes the pilot ratios "B (9,1), φ̂ (9,6), and pykan (19,8)"; these are values of one
chaotic training run per seed -- on the bench B 8.6, phi-hat 14.9, pykan 19.8 (unchanged). Text consequence:
precision of citation (the decision drawn from them is unchanged).

## Decision (2026-11-11)

Accepted under the trajectory-sensitivity rule. All verdicts are unchanged: the 10 % criterion passes for the same
2 of 16 pairs, `all_pass` stays False, the N5 best configuration (11), the full order and `val_best` are identical.
The four pilot ranking rows that change on fresh runs fail the 10 % criterion before and after. The 10000-epoch RMSE
of phi_hat and B is chaotic: for B (no stable switch) old/new grow from ~1e-16 (epoch 10) to 0.65 (epoch 5000), and a
start perturbed by 2^-52 ... 2^-48 in the former code moves the values by 0.18 ... 0.99. The one job flagged
"port defect" by `sensitivity_check` at 2^-50 alone (a1 phi_hat H kappa=2 seed 103) moves by 0.85 ... 0.99 at the
neighbouring perturbations, i.e. it is chaotic as well.
Text consequence: the manuscript does not cite T-ML-10. The protocol T-ML-10-p5.md quotes pilot ratios
"B (9.1), phi_hat (9.6), pykan (19.8)" from single chaotic runs; they are reproducible only in order of magnitude.
