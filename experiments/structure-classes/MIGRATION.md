# Migration of E16 to the bench (phase 3, 2026-11-11)

Status: **stopped for the author's decision** -- criterion 1 exact (both raw files at rtol 0, three tables
byte-identical); criterion 2: ceilings and L = 1 training pass, L = 2 training shows trajectory sensitivity
(rule 3g evidence below) with all 5 verdicts and every trend unchanged, but **three printed table entries change
in the third significant digit** when the tables are built from the fresh runs -- by the brief, a table change
stops the experiment.

Code: suite `bench/src/minimal_kan_bench/suites/approx_e/` (shared with E0, E5, E5b): task `structure-classes`
(`_st_task.py`, a subclass of `md-ceiling` of E5: same `joint_lsq_L1`, `make_kan`, `train_best`), three E16
targets registered there (`e:mixed1d_md` -- mixed1d on the 'e56' probe of `common_e56` with the former structure
'mixed'; `e:mix2d_three`, `e:comp2d_poly` -- former local targets of `run_e16_structure.py`), analysis kind
`structure-classes` (`st_analysis.py`: parts 1-4 of `run_e16_structure.py` and the statistics of
`run_e16_l2_seeds.py`) and tables tab:e16-* (`st_tables.py`, formatting copied from `make_tables_e16.py`). Cells
part=seeds10 hold the 10-seed L = 2 re-run; the former file keeps only the sorted values, so the record compares
the sorted list. Old code (`core.*`, `common_e56.py`) is not imported by the new path. Shared bench files untouched.

## Criterion 1 -- analysis of the stored cells: PASSED (exact)
`mkbench analyse E16` on the stored `historical external manuscript source (not included)/E16/raw/E16-structure.json` (48 ceiling cells; 234 training runs:
8 targets x 6 variants x 3 seeds at L = 1, 5 x 6 x 3 at L = 2) and `E16-l2-seeds.json` (30 cells x 10 seeds), read
in place: `analysis.json` `structure` equals `data` of the first file and `l2_seeds` equals `data` of the second
on every key and value with rtol = 0 (0 differences, same order; includes `_recheck` max |dev| 0.0959 %, no
deviations, spreads, and the 5 x 'indistinguishable' summaries). The three tables are byte-identical to
`historical external manuscript source (not included)/E16/tables/` after the `% GENERATED` line. Plan (312 jobs) = stored records.

## Criterion 2 -- resample of every record
`mkbench resample E16 --cells 1000 --steps 3 --sample-seed 2026 --atol 1e-12` (all 312 records, 0 unmatched,
~36 min on a loaded machine, one thread; log, fresh records and the evaluation in
`~/.veai/temp/mkarch/3/approx_e/E16/{resample-all.log,resample-all.json,eval_resample.py}`):
- Ceiling, 48 cells: 46 above 1e-12 within rel 3.8e-13; 2 below 1e-12, compared by outcome (rule 3a):
  (add2d_poly, B) 1.249e-15 -> 1.281e-15, (add2d_poly, cubic) 1.980e-15 -> 1.980e-15.
- Training L = 1, 144 runs: all within rel 5.4e-11.
- Training L = 2, 90 runs (3 seeds): 76 within rel 1e-5, **14 beyond** (max 2.0e-2; B 1, T 5, H 8).
- 10-seed L = 2, 300 values: 244 within rel 1e-5, **56 beyond** (max 3.0e-2; B 8, T 20, H 28). By target (both
  L = 2 parts): sep2d_exp 29, comp2d_exp 21, comp2d_poly 17, sep2d_harm 2, comp2d_harm 1.
- Late-trajectory fields (fresh `best_epoch(s)`, `linf_test`, `n_params`, `rmse_seeds`) are not stored and not
  compared; ceiling `cond` not compared (rank-deficient, see criterion 3), ceiling `linf` compared and within rtol.

### Effect on the result (analysis and tables from the fresh records)
- Verdicts: all 5 L = 2 targets stay 'indistinguishable' (between / within: sep2d_harm 1.603 / 45.05 unchanged;
  sep2d_exp 7.398 -> 7.396 / 166.10 -> 165.36; comp2d_harm 4.702 / 150.42 unchanged; comp2d_exp 3.638 -> 3.632 /
  29.67 -> 29.66; comp2d_poly 7.621 -> 7.614 / 656.19 unchanged). Part 2 re-check unchanged (0.0959 %, none above
  5 %). Part 4 spreads change at most 4e-6 relative (comp2d_poly train_L2 5.572684 -> 5.572687).
- tab:e16-mixed: identical.
- **tab:e16-structure: 2 rows differ** -- add2d_poly B ceiling 1.25e-15 -> 1.28e-15 (machine level, rule 3a) and
  sep2d_exp 'training, L = 2' (10-seed medians): B 1.43e-3 -> 1.44e-3, T4* 2.04e-3 -> 2.05e-3.
- **tab:e16-l2: 3 rows differ** -- sep2d_exp B median 1.43e-3 -> 1.44e-3, T4* median 2.04e-3 -> 2.05e-3; comp2d_exp
  H3* min 6.1e-4 -> 6.2e-4 (stored 6.1157e-4, fresh 6.1508e-4).

### Cause (rule 3g evidence; `cause.py`, `cause.log` in the same temp directory)
Former code in a git-archive copy (`common_e56.run_training` + `make_model`, `make_generating(stable=False)` as
published), seed 2 of the three runs behind the changed entries:

| run (L = 2, seed 2) | stored = former plain | former stable | former plain, weights x(1+2^-50) | new path |
|---|---|---|---|---|
| B x sep2d_exp | 1.492084e-3 | -- (no switch) | 1.496116e-3 (rel 2.7e-3) | 1.496412e-3 (rel 2.9e-3) |
| T4* x sep2d_exp | 2.127617e-3 | 2.126564e-3 (rel 5.0e-4) | 2.128884e-3 (rel 6.0e-4) | 2.128758e-3 (rel 5.4e-4) |
| H3* x comp2d_exp | 6.115748e-4 | 5.972874e-4 (rel 2.3e-2) | 6.043418e-4 (rel 1.2e-2) | 6.150821e-4 (rel 5.7e-3) |

The former code reproduces the stored values exactly; a 2^-50 perturbation of the initial weights in the former
code moves them as much as the port does. For B (no frame switch) old and new agree to 2.4e-15 after 100 epochs,
4.2e-15 after 200, then 2.0e-8 (400), 1.2e-5 (600), 1.2e-3 (800), 3.7e-3 (1000), 2.9e-3 (1200): rounding-level
differences (summation order of the layer) grow along the Adam trajectory of the two-layer network. Same
mechanism as E5b at L >= 3; here already at L = 2 on sep2d_exp, comp2d_exp, comp2d_poly (L = 2 runs of E5 on
sep2d_harm and comp2d_harm were within 1e-5, as they are here except 3 values).

## Criterion 3 -- rank-deficient designs: 42 of 48 ceiling cells
As in E5, the L = 1 block design repeats the constant in every block: for the 7 two-dimensional targets cond2 =
9.3e14 ... 4.1e15 (stored `cond`); mixed1d (d = 1) is full-rank (cond2 7.1 ... 38). gelsd returns the minimum-norm
solution, the residual is unique; above 1e-12 all ceilings agree within rel 3.8e-13.

## Text consequence
Precision of citation: the L = 2 training values of E16 (tab:e16-structure rows 'training, L = 2', tab:e16-l2) are
reproducible only to ~1e-2 relative (third significant digit); the verdict "variants indistinguishable at L = 2"
(5 of 5 targets) is robust. L = 1 rows and ceilings are reproducible to the printed digits.

## Not changed
`historical external manuscript source (not included)/E16/` (scripts, raw, tables), `historical external manuscript source (not included)/common/` are untouched; they go in phase 5.

## Decision needed
Accept the L = 2 rows by verdict (rule 3g extended to a third-digit change of three printed table entries, which a
2^-50 weight perturbation in the published code produces as well; the published tables stay those of the stored
run, reproduced byte for byte by criterion 1), or require another treatment.

## Decision (2026-11-11)

Accepted by verdicts under the trajectory-sensitivity rule. The published tables are those of the stored run and
reproduce byte for byte (criterion 1). Training values at L = 2 are determined only to ~1e-2 relative: the old code
with `stable=False` reproduces them exactly, a 2^-50 weight perturbation in the same old code moves them as much as the
port does, and for B (no stable switch) old/new diverge along the epochs 2.4e-15 -> 1.2e-5 -> 2.9e-3. Fresh runs move
three printed L = 2 entries in the third digit; the verdict (5/5 targets indistinguishable at L = 2) is unchanged.
Text consequence: L = 2 values in tab:e16-structure and tab:e16-l2 must not be quoted beyond two significant figures.
