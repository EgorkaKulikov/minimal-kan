# Migration of E5b to the bench (phase 3, 2026-11-11)

Status: **stopped for the author's decision** -- criterion 1 exact (table byte-identical, stored depth medians
at rtol 0, every printed slope/constant/trend reproduced); criterion 2: part 1 (identity) within 1.3e-8 and all
depth runs at L = 1, 2 within rel 1e-5, but **23 of the 36 depth cells at L = 3, 4 differ beyond rel 1e-5 (max
2.7e-2)**. The cause is NOT (only) the plain vs stable T/H frames: the polynomial family B, which has no frames,
diverges as well (9 of the 23). All 12 trend verdicts are unchanged; the table (part 1) is not affected.

Code: suite `bench/src/minimal_kan_bench/suites/approx_e/` (shared with E0, E5): task `identity-depth`
(`_id_task.py`; target `e:identity`, metric `eps_rel`; the depth part reuses `_md_fit.train_best` (former
`run_training`) and builds the KAN on `minimal_kan.nn.KAN` with `base='silu'`, xavier, clamp to [-1, 1] for
mode `base`, as the former `MinimalSplineKAN(use_base=True)`), analysis kind `identity-depth` (`id_analysis.py`:
the printed parts of both former scripts) and `table-E5b-identity.tex` (`id_tables.py`). Gate as in E0. Old code
is not imported by the new path. The figures fig-E5b-*.pdf of `make_tables_figures_e56.py` are not produced.

## Stored values
- Part 1 has no stored JSON (the former run printed `E5b-identity.txt`; `make_tables_figures_e56.py` recomputes
  the table). Reference: `results/reference/legacy-identity-oldcode.json`, computed by the former functions
  (`common_e56.identity_cost`, core `MinimalSplineBasis` with `make_generating(stable=False)` = the frames of the
  published run, `core.gate.run_gate`, `cubic_basis_for`) in a `git archive HEAD` copy
  (`~/.veai/temp/mkarch/3/approx_e/E5b/old_identity.py`). It equals all 60 printed values of
  E5b-identity.txt (and the 30 of the published table) at the printed precision. The same file keeps the values
  with the stable frames: max rel difference plain vs stable above 1e-12 is 1.2e-8 (T_2, n = 160).
- Part 2: `historical external manuscript source (not included)/E5b/raw/E5b-depth.json` read in place (`task_params.legacy_depth`): 72 cells = 3 targets
  x 2 modes x 3 variants x 4 depths, each the median over seeds 1, 2 (the seeds themselves were not stored).

## Criterion 1 -- analysis of the stored values: PASSED (exact)
`mkbench analyse E5b`: `analysis.json` `depth` equals E5b-depth.json with rtol = 0 (same key order);
`table-E5b-identity.tex` is byte-identical to `historical external manuscript source (not included)/E5/tables/` after the `% GENERATED` line; the
orders in h (T 2.982 ... 3.177, H 2.976 ... 2.960), exponents in gamma/kappa, C (min 0.0093, max 0.0218, mean
0.0104, spread 134.2 %), practical n and all 12 depth trends equal E5b-identity.txt / E5b-depth.txt as printed
(checked in the test).

## Criterion 2 -- resample of every cell
`OMP_NUM_THREADS=1 mkbench resample E5b --cells 1000 --steps 1 --sample-seed 2026 --atol 1e-12` (all 132
records, ~17 min, one thread; log and fresh records `~/.veai/temp/mkarch/3/approx_e/E5b/resample-all.{log,json}`):
- Identity, 60 cells: above 1e-12 max rel 1.25e-8 (the stable frames of `minimal_kan.basis`; same size as the
  former code's own plain vs stable difference). Below 1e-12 (machine level, rule 3a, compared by outcome --
  machine zero): B at all six n (6.1e-16 ... 1.5e-15 -> 6.7e-16 ... 2.0e-15) and cubic at all six n (equal).
- Depth (training, reported value = median best test RMSE), 72 cells: L = 1: 18/18 within 5.5e-12; L = 2:
  18/18 within 5.0e-6; L = 3: 8/18 within 1e-5; L = 4: 5/18 within 1e-5. **23 beyond rel 1e-5**:

| cell | stored | fresh | rel |
|---|---|---|---|
| B add2d_harm nobase L=3 | 3.493705e-03 | 3.589209e-03 | 2.7e-02 |
| T4* add2d_harm nobase L=3 | 2.305547e-03 | 2.341387e-03 | 1.6e-02 |
| H3* sep2d_harm nobase L=4 | 1.743967e-02 | 1.730301e-02 | 7.8e-03 |
| H3* comp2d_harm nobase L=4 | 1.043002e-01 | 1.035473e-01 | 7.2e-03 |
| B sep2d_harm nobase L=4 | 1.701219e-02 | 1.711495e-02 | 6.0e-03 |
| T4* sep2d_harm nobase L=4 | 1.488027e-02 | 1.494516e-02 | 4.4e-03 |
| T4* add2d_harm base L=3 | 2.889890e-02 | 2.878346e-02 | 4.0e-03 |
| T4* add2d_harm base L=4 | 3.185441e-02 | 3.174270e-02 | 3.5e-03 |
| H3* sep2d_harm base L=4 | 3.472436e-02 | 3.481958e-02 | 2.7e-03 |
| H3* add2d_harm base L=3 | 2.252076e-02 | 2.247566e-02 | 2.0e-03 |
| B sep2d_harm base L=4 | 3.532506e-02 | 3.526519e-02 | 1.7e-03 |
| H3* comp2d_harm base L=4 | 4.090828e-02 | 4.096617e-02 | 1.4e-03 |
| B comp2d_harm base L=4 | 3.340906e-02 | 3.344778e-02 | 1.2e-03 |
| T4* comp2d_harm nobase L=4 | 1.119796e-01 | 1.120749e-01 | 8.5e-04 |
| B add2d_harm base L=4 | 4.649785e-02 | 4.653080e-02 | 7.1e-04 |
| T4* sep2d_harm base L=4 | 3.680512e-02 | 3.678452e-02 | 5.6e-04 |
| B sep2d_harm nobase L=3 | 9.913168e-02 | 9.909266e-02 | 3.9e-04 |
| H3* sep2d_harm nobase L=3 | 1.051369e-01 | 1.051742e-01 | 3.5e-04 |
| B comp2d_harm nobase L=4 | 1.046769e-01 | 1.046958e-01 | 1.8e-04 |
| B comp2d_harm nobase L=3 | 1.406679e-01 | 1.406920e-01 | 1.7e-04 |
| H3* comp2d_harm nobase L=3 | 1.364848e-01 | 1.364692e-01 | 1.1e-04 |
| T4* sep2d_harm nobase L=3 | 9.950367e-02 | 9.951379e-02 | 1.0e-04 |
| B add2d_harm base L=3 | 2.734808e-02 | 2.734554e-02 | 9.3e-05 |

- Effect on the result: the analysis of the fresh records gives the same trend in all 12 (target, mode,
  variant) rows; G changes at most in the third digit (largest: add2d_harm nobase H3* L=3 0.250 -> 0.257,
  sep2d_harm nobase H3* L=4 0.975 -> 0.989). No table uses part 2 (only the former figure fig-E5b-depth.pdf).
- Late-trajectory fields: fresh `rmse_seeds`, `best_epochs` have no stored counterpart (`resample_ignore`).

### Cause (verified, not adjusted)
1. The former code reproduces the stored file exactly: `common_e56.run_training` + `make_model` in the
   archive copy with `stable=False` gives the stored medians bit for bit for B add2d_harm nobase L=3 and L=4,
   B sep2d_harm nobase L=4 and L=1, T4* add2d_harm nobase L=3, H3* sep2d_harm nobase L=4
   (`old_depth.py`, `old-depth-plain.log`).
2. The former code with the stable frames diverges like the new path: T4* add2d_harm nobase L=3 2.321825e-3
   (stored 2.305547e-3, new 2.341387e-3), H3* sep2d_harm nobase L=4 1.733524e-2 (stored 1.743967e-2, new
   1.730301e-2) -- rel 7e-3 / 6e-3 from the stored values.
3. But B, which has no T/H frames, diverges too. Former and new models of B have the same initial values and
   outputs to 4e-16 (different summation order of the layer); along the training of B add2d_harm nobase L=3,
   seed 1, the best test RMSE of old vs new agrees to 2e-14 after 200 epochs, 4e-11 after 400, 1.4e-6 after 600,
   4.7e-3 after 800 and 3.8e-2 after 1200 (`cmp_traj.py`). At L >= 3 (two compositions of trained edges) the
   Adam trajectory amplifies rounding-level differences exponentially; at L = 1, 2 it does not within 1200
   epochs. So the divergence is a property of the deep training runs (sensitivity to rounding), shared by the
   frame change and by any change in summation order; it is not a fault of the migration and not fixable short
   of reproducing the former kernels' floating-point order.

## Criterion 3 -- rank-deficient designs
Part 1 designs are full-rank 1-D collocation matrices (n + 2 columns on 8001 points); none is rank-deficient.
Part 2 has no least-squares design.

## Not changed
`historical external manuscript source (not included)/E5b/`, `historical external manuscript source (not included)/E5/` (table, figures), `historical external manuscript source (not included)/common/` are untouched; they go in phase 5.

## Decision needed
Accept the 23 deep (L = 3, 4) depth cells (rel 9.3e-5 ... 2.7e-2; trends and the table unchanged) as rounding
sensitivity of deep Adam runs -- e.g. compare L >= 3 cells of this experiment by verdict (trend) only -- or
require another treatment.

## Decision (2026-11-11): depth L >= 3

Accepted by verdicts. The 23 cells beyond rel 1e-5 at L = 3, 4 (max 2.7e-2) are trajectory sensitivity of deep Adam
runs, not a porting defect: for the polynomial family B (no stable/unstable frame switch) the old and new models agree
at the start to 4e-16 and differ only in summation order, and the gap grows along the trajectory (2e-14 at epoch 200,
4.7e-3 at 800, 3.8e-2 at 1200). The same rounding-level perturbation in the old code would move these medians as much.
All 12 trends are unchanged, G moves in the third digit at most (0.250 -> 0.257), part 2 has no table. Part 1
(identity) and depth L = 1, 2 pass rel 1e-5. Text consequence: E5b depth medians at L >= 3 are reproducible only to
~1e-2 relative and must not be quoted beyond that.
