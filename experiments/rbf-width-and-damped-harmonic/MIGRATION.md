# Migration of EX1 + EX2 (= EC5) + EC4 -> experiments/rbf-width-and-damped-harmonic

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.
Former source: `experiments/kan2/scripts/run_ex1.py, ex1_cells.py, ex1_rbfw.py, run_ex2.py, ex2_common.py,
ex2_interp.py, ex2_io.py, summarize_ex.py, ex_sum_lib.py, ex_sum_ex1.py` (+ run_ec1 / ec1_* / run_ec2 / ec2_* /
es2_stlsq / stlsq_* / es24_common); raw `experiments/kan2/raw/EX1-all.json, EX2-lsq.json, EX2-EX2_train_s{1-4,5-7,8-10}.json`
(read in place); read-only inputs `EC1-all.json`, `EX2-timing.json` (EX2t), `EX3-extended.json` (EX3).
Suite: `kan2_compare_e/ex` (task `kan2-ex`, analysis kind `kan2-ex`); reuses the suite's `_nets`, `_train` (EC2
training protocol) and `ec1` (targets, cells, N_tol summaries, dense n, censor); STLSQ is a copy of `shape_e/_stlsq.py`.

## Criterion 1: analysis of the stored raw data
`mkbench analyse` on the stored records (10 EX1 cells, 1 LSQ record set, 110 training records):
`results/tables/EX-summary.txt` is **byte-identical** to the former `experiments/kan2/raw/EX-summary.txt` (`cmp`;
`compare_tables` = []), INTEGRITY PASS. The 13 RBF-w / RBF-w_n pair summaries recomputed from the stored records equal
the stored `EX1-all.json` summaries (compare_json rtol 0); the EX2 N_tol table (from EC1-all + EX1 summaries) equals
the stored `EX2-lsq.json` `N_tol` exactly. Verdicts: H-EC1-RBF REFUTED (34 hyp cells: WIN 5, A-4 23, not_comparable 3,
both_fu 2, ill_cond_rule 1); EX2 columns E WIN 12; N_tol 1e-4 WIN 4 / PARITY 8; 1e-6 WIN 4 / PARITY 4 / LOSS 4;
t_tol LOSS 9 / PARITY 3; EC4 recommendation «depends on parameters»; H-EC5 REFUTED. The EX3 section of the file is
only formatted from the stored EX3-extended.json (migrated in target-structure-in-edges).

## Criterion 2: resample
| part | records | beyond | max_rel |
|---|---|---|---|
| EX1: RBF-w scans, all 10 targets (425 level records incl. RBF-w_n x 5 data seeds, 52 censored cells with dense n, control) | 10 | 0 | 0 |
| EX2 LSQ at 12 coefficients (14 records; c12, theta-hat_n x 5, tau_t, tau_pre, e_fit_exact) | 1 | 0 | 0 |
| EX2 training, 11 variants x seeds 1-10 (E, all 85 checkpoints, S_tol, s_pre, e_theta_fit, direct reading, STLSQ) | 110 | 0 | 0 |

**Full recompute** of all 121 stored records by the new suite (two processes, 2 torch threads as stored, ~6 min):
every compared field is **bit-identical** (max rel 0; ignored only `t`, `t_train`, `t_wall` -- times). This includes
all records behind tab:C-params (RBF-w column), tab:C-damped and the EC4 rows of tab:C-classes.

## Rules applied
- 3, 3a: RBF-w designs are ill-conditioned / rank-deficient in 287 of 425 stored level records (from N = 9; cond2 up to
  1.96e19, rank deficiency up to 194; e.g. ET(1,5) N = 256: cond2 1.77e18, deficiency 138); outcomes compared --
  identical anyway (bit-identical records). The `ill_cond_rule` exclusion (1 cell: ET(1,5) theta-hat_n, 1e-6) is reproduced.
- 3b: reported quantities (E medians, N_tol, steps to tau, e_theta_fit) exact; secondary trajectory fields exact.
- 3g: not triggered (no divergence). For the record, perturbing the initial weights x(1+eps), eps in
  {+-2^-52, +-2^-50, +-2^-48}, moves E of the tab:C-damped runs as listed in «Sensitivity» below.
- 3v: not triggered (ExpTrig / Poly / competitor bases; no T/H frames).
- Timing (EX2t): not run, not compared; the t_tol column reads the stored `EX2-timing.json` (check in timing_e).

## Sensitivity (informational; rule 3g not needed)
New code, initial weights x(1+eps), eps in {+-2^-52, +-2^-50, +-2^-48}: E of theta-hat_n seed 1 (9.60e-5) moves by at
most 2.0e-11 rel, seed 6 by 3.0e-8, B seed 1 (0.0443) by 1.4e-11. The tab:C-damped medians (6.82e-5 vs 4.43e-2) are
far from any threshold; their outcomes (A-4 ratio 650 >> 2) cannot flip by round-off.

## Risk from the card: width c* at the edge of the search grid
- Counts reproduced from the stored records: c* = 16 (upper edge) in **146 of 425** level records; exact validation
  2/17, 0/17, 1/17, 2/17, 3/17, 2/17 (f2:0.01, f2:0.001, ET(0.5,3), ET(1,5), EP(2,7), TE(20)), es3a 2/17, es3c 1/17;
  noisy validation (RBF-w_n, M3) ET(1,5) 38/85, EP(2,7) 50/85, TE(20) 45/85 (analysis.json `EX1.c_edge`).
- Round-off flip of the c* choice (`reference_platform` concern): the smallest relative distance of any stored E_val
  from the tie threshold e0(1+1e-3) is **1.4e-5** (EP(2,7) RBF-w_n N = 21, seed 3) -- nine orders above round-off; the
  choice is stable across platforms. The selection is not marked reference_platform beyond the quick resample test.
- Grid extension (descriptive, outside the frozen protocol; reproduces the former role-12 check
  `papers/new-kan2/reviews/ex12-val/v_cells.py` / `validation-report-EX12.md` §3, done with the new code):
  c in {..., 16, 24, 32} -> on ET(1,5) theta-hat_n vs RBF-w_n, tau 1e-4: N_x per seed [21,21,27,21,48] -> [21,21,27,21,111]
  (A-28 median stays 21, outcome A-4; strict-scan median 21 -> 84, strict outcome WIN, sign 5/5 p = 1/32); tau 1e-6:
  64 -> 194, ill_cond exclusion disappears, outcome WIN. EP(2,7) and TE(20) outcomes unchanged (A-4 / WIN). Noisy
  validation moves c* beyond 16 while the exact-data error grows (former report: ET N = 64, 1.2e-6 -> 3.4e-4): the
  frozen edge works in favour of RBF-w_n. The manuscript's sentence "Expanding the set of c values to 32 changes the outcome
  of one comparison (ET(1,5), θ̂ₙ, 1e-4) from a ratio below 2 to a win" matches the former validation, which
  counted N_x by the strict scan (21 -> 84); with the A-28 N_tol of the protocol the 1e-4 cell stays A-4 and the 1e-6
  cell (now excluded by ill_cond) becomes WIN. Either way the count of wins on the extended grid is 6 instead of 5
  (one cell), H-EC1-RBF stays REFUTED (20 delta+- cells, edge only at N <= 6). See NEW-KAN2-CORRECTIONS.
- Probe / forecast (`ex_probe.py`, `ex12_smoke.py`, `ex1_forecast*.py`, `ex1_m3_check.py`, `ex2_stlsq_check.py`,
  `ex_sum_sign_synth.py`, `summarize_ex.py --probe`): `raw/probe/` absent in the repository -> historical record, not
  recomputed. A copy of the probe outputs exists in Scientific Agents `papers/new-kan2/experiments/raw/probe/`
  (EX-summary-probe.txt, EX1-forecast*.txt, EX2-probe-*.json ...); not needed for criterion 1 (stored tables exist).

## Decision
Migrated. Criterion 1 exact (EX-summary.txt byte-identical, 13 pair summaries, EX2 N_tol); criterion 2: full recompute
of all 121 stored records bit-identical; verdicts H-EC1-RBF REFUTED, H-EC5 REFUTED, EC4 «depends on parameters»
unchanged; manuscript tables unchanged.

## Text consequence
new-kan2 sec8 `tab:C-params` (RBF-w column 5 / 23 / 3 / 2 / 1 of 34), `tab:C-damped` (12 / 4+8 / 4+4+4 / 0+3+9;
6.8e-5 vs 4.43e-2; 1600 vs 1500 steps; 0.712 vs 0.245 ms -- stored EX2t, check in timing_e; direct reading 6.0e-3),
`tab:C-classes` rows "same, versus the Gaussian basis" and "damped harmonic, four quantities" ("depends on
parameters"): **no correction**. Optional precision: the c = 32 sentence -- see "Risk" above.
When phase 5 moves the raw, only the data path changes (experiments/kan2 -> experiments/rbf-width-and-damped-harmonic).
