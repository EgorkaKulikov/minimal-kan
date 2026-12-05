# Migration of E12 to the bench (phase 3, 2026-11-11)

Code: suite `bench/src/minimal_kan_bench/suites/layers_e/` (shared by the layer experiments E12, E13, E15; only
E12 is ported now): targets `he:<name>` (formulas and sup-norm scaling of the former `AdditiveTarget`), edges of
one `minimal_kan.nn.KANLayer` with one `minimal_kan.nn.EdgeSpec` per input (B = `Poly`, T = `LocalTrig`,
H = `LocalHyp`), gate = construction with the checks of `minimal_kan.basis.checks` (Wronskian, degenerate steps)
+ finite values + partition of unity <= 1e-11 on 40 n points; task `layer-lsq` (every unit of the blocks of
`run_e12_hetero.py`, `run_e12_revision.py`, `run_e12_scan_all_n.py` is a cell: 136 cells), depth pilot on
`minimal_kan.nn.KAN`, analysis kind `hetero-edges`, tables tab:e12-hetero / -scan / -select. The reproduction
residual of the revision block B-1 (former gate metric Q4) is computed from `MinimalSplineBasis.chain_columns`.
Old code (`core.{kan_layer,minimal_spline_basis,gate}`) is not imported by the new path.

## Criterion 1 -- analysis of the stored units: PASSED (exact)
`mkbench analyse E12` on the stored raw files (read in place, 136 units): `results/analysis.json` equals
`E12-hetero.json` (H_A, stability, verdicts, H_C, H_B_pilot), `E12-revision.json` (B1_n_extension, B1_cause,
M2_dense_scan, M3_stability) and `E12-scan-all-n.json` (`scan_all_n`) with rtol = 0 (0 differences; `meta` is
not part of the analysis); the three tables are byte-identical to `historical external manuscript source (not included)/E12/tables/` after the
`% GENERATED` line.

## Criterion 2 -- resample of every cell
`mkbench resample E12 --cells 1000 --steps 1 --sample-seed 2026` (all 136 cells; 125 least-squares cells ~63 s,
11 pilot cells ~400 s): 136 compared, 0 unmatched, 0 structural / string / boolean differences (specs of the
edges, chosen spaces, gate flags, best names, lists below 1e-12 all equal).

### Least squares (125 cells): PASSED within the rounding rules, except 4 values at n = 320 (author's decision)
- Values >= 1e-12, n <= 160: max rel 1.2e-7 (<= 1e-6).
- Below 1e-12 (rule 3a, 67 values in 57 cells): the exact fits (hetero / hetero-TH on mix2 and mix3; hetero,
  hetero-wrong, uni-T on same2; select mix2 / same2; stability of the exact configurations; hetero of the
  extension and scan blocks; repro_T / repro_H at n <= 160): stored 1e-15 ... 6.3e-13, fresh 1e-16 ... 8.7e-15.
  Derived from them (not compared by value): gap_orders (extension and scan, 12 values: 10.8/10.0/8.5/7.0/5.5/4.0
  -> 10.7/10.1/8.8/8.2/7.5/6.5 at n = 10 ... 320), ratio hetero / best uniform, spread of `hetero` (2.37 -> 6.03).
- Rule 3 (rank-deficient designs: the constant lies in every edge space, rank = columns - (d - 1)): `cond` of all
  78 he-edges / extension cells, cond2 2.4e12 ... 1.0e16 (list: `results/PROVENANCE-migration.json`,
  `cond_cells`); compared by outcome only.
- Beyond tolerance, above the threshold: extension n = 320 -- uni-H = best_uniform 6.5721883e-9 -> 6.5721813e-9
  (rel 1.07e-6), uni-T 1.8006303e-8 -> 1.8006335e-8 (rel 1.82e-6); repro n = 320 -- repro_H 1.44e-12 -> 1.1e-16
  (just above the 1e-12 threshold; same class as the repro values below it).
- Outcomes and verdicts: unchanged -- H-A criteria (1)/(2)/(3) True/True/True for mix2 and mix3; controls
  passed, collapsed configurations equal; H-C choices equal (match True / True / False, 81 combinations);
  best uniform H_1.75 at every n, second H_1.5, no uniform space below 1e-12; tables from the fresh cells
  differ only in the machine-level entries (hetero rows, scan column 1 and gap column, select errors of mix2 /
  same2).

#### Cause (verified, not adjusted)
The published run used the former core basis in the plain frames (1, sin, cos) / (1, sinh, cosh) (stable frames
became the default later). The former script with `make_generating(stable=False)` reproduces the stored hetero
errors at n = 10 / 40 / 160 / 320, repro_T and uni-H at n = 320 to all printed digits; with the stable frames it
gives hetero 2.3e-15 and uni-H 6.5721813e-9 at n = 320 -- the fresh values. The plain frames lose ~eps/(lambda h)^2
at small lambda h (lambda h = 0.0125 at n = 320), which is the growth of "hetero" and "repro" with n in the
revision block B-1: with the stable frames hetero stays at 1.8e-15 ... 4.2e-15 up to n = 320.

### Pilot H-B (11 cells, training): NOT PASSED under rule 3b -- stopped for the author's decision
Reported quantities (medians; gains uni-B / uni-T and uni-B / hetero in `H_B_pilot`): L = 1 uni-T at machine
level (5.2e-16 -> 3.4e-16, rule 3a); L = 1 uni-B, L = 2 all schemes: rel <= 1e-14; L = 4 hetero 1.7e-6, uni-B
5.9e-6 (<= 1e-5); beyond 1e-5: L = 3 uni-T 1.940157e-3 -> 2.035232e-3 (rel 4.7e-2), L = 3 hetero 2.6e-4, L = 3
uni-B 3.2e-5, L = 4 uni-T 1.45e-4. Gains: L = 3 gain uni-T over uni-B 1.021 -> 0.973 (crosses 1); others equal to
<= 3e-4. Secondary min / max of the seeds (not compared): up to rel 0.67 (L = 3 uni-T max 2.0e-3 -> 6.2e-3).
Cause (verified): (a) T edges -- the former script with the stable frames gives L = 3 uni-T median 2.0352327e-3
(the fresh value), with the plain frames 1.940157e-3 (the stored one); (b) B edges -- initial coefficients are
identical and the forward passes of the former and the new network agree to 3e-16 for 1000 Adam epochs; the
difference appears after ~1000 epochs (4.3e-7 at epoch 2000, seed 3) -- rounding of a different summation order
amplified by the late Adam trajectory. The pilot has no verdict in the plan and enters no table.

## Not changed
`historical external manuscript source (not included)/E12/` (scripts, raw, tables), `tools/reproduce_paper.py` are untouched; removed in phase 5.

## Decision (2026-11-11)

1. LSQ part, n = 320 (uni-H/best_uniform rel 1.07e-6, uni-T 1.82e-6, repro_H 1.44e-12 -> 1.1e-16): accepted under the
   stable-frames rule. The old script with `stable=False` reproduces the stored values in every printed digit, with
   stable frames it gives the fresh ones; all verdicts (H-A (1)/(2)/(3), controls, H-C choice, best uniform H_1.75)
   are unchanged. The published tables remain reproducible bitwise from the stored raw.
   Text consequence (for the author): the growth of the "coordinate-wise" error with n in revision block B-1 is an
   artifact of the old unstable frames — with stable frames it stays 1.8e-15...4.2e-15 up to n = 320, and the gap in
   tab:e12-scan at n = 320 becomes 6.5 orders instead of 4.0. The manuscript statement and table should be revisited.
2. Pilot H-B (training, no verdict, not in any table): accepted as descriptive under the trajectory-sensitivity rule.
   T edges differ by the stable-frames switch (old script with stable frames gives the fresh 2.0352327e-3); B edges
   agree to 3e-16 up to epoch 1000 and drift to 4.3e-7 by epoch 2000 (summation order amplified by late Adam).
   Text consequence: the L = 3 ratio uni-T/uni-B (1.021 stored, 0.973 fresh) is within this sensitivity; no claim that
   T is better or worse than B at L = 3 may rest on the pilot.
