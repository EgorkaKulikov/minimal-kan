# Migration of E0 to the bench (phase 3, 2026-11-11)

Code: suite `bench/src/minimal_kan_bench/suites/approx_e/` (shared by the approximation experiments E0, E5,
E5b, E16; only E0 is ported now): task `lsq-ceiling`, methods `lsq-ms` / `lsq-ms-scan` / `lsq-bspline-cubic`,
targets `e:<former name>` (formulas of the former `core.targets`, normalisation of `common.NormalizedTarget`),
analysis kind `lsq-ceiling` (blocks of `run_E0.py`) and tables T1-T3 (former `make_tables.py`).
Fits: `minimal_kan.fit.lsq_fit_function` (minimal splines), the same protocol for the cubic reference
(`minimal_kan.baselines.BSplineBasis`, G = n - 1, clamped as before). Gate: construction with the checks of
`minimal_kan.basis.checks` (Wronskian, degenerate steps), finite values, partition of unity <= 1e-11 on 40 n
points. Old code (`core.{minimal_spline_basis,gate,lsq_fit}`, `common.py`) is not imported by the new path.

## Criterion 1 -- analysis of the stored cells: PASSED (exact)
`mkbench analyse E0` on the stored `historical external manuscript source (not included)/E0/raw/E0-matrix.json` (405 matrix cells, 48 scan cells, read
in place): `results/analysis.json` equals the stored JSON on all its keys (`ns`, `targets`, `gamma0`, `kappa0`,
`matrix`, `gamma_scan`, `gate_log`, `diag_ok`) with rtol = 0 (0 differences); the three tables are
byte-identical to `historical external manuscript source (not included)/E0/tables/` after the `% GENERATED` line; `mkbench verify E0`: identical.

## Criterion 2 -- resample of every cell: PASSED within the rounding rule
`mkbench resample E0 --cells 1000 --steps 1 --sample-seed 2026` (all 453 cells, ~40 s):
- 425 / 453 cells within rel 1e-6 on every field (rmse, linf, cond, n_basis, gate, gamma); max rel among all
  values >= 1e-12 is 2.5e-8; with an absolute floor of 1e-12 there are 0 differences (max rel 2.4e-13).
- 28 cells differ beyond rel 1e-6: exactly the matched pairs of the diagonal -- (poly1d, B), (harm1d, T4*),
  (harm1d_full, T4*), (exp1d, H3*), (exp1d_full, H3*) at all five n, and the three scan cells at
  gamma/gamma0 = 1 -- where both values are rounding noise: stored <= 1.01e-14, fresh <= 1.02e-15
  (e.g. exp1d x H3*, n = 80: 1.01e-14 -> 5.7e-16).
- Effect on the result: gate rejections 0 / 0; prediction L4 confirmed in both; gains G (floor 1e-13) max rel
  6.4e-9, 0 of 360 changes of G > 1, scan gains within 1e-6. Tables from the fresh cells differ only in these
  machine-level entries.

### Cause (verified, not adjusted)
The published run used the former core basis in the plain frames (`make_generating(stable=False)`; the stable
T/H frames became the default later). Re-running the former `lsq_fit_edge` with `stable=False` reproduces the
stored rmse of all 135 B / T4* / H3* cells exactly (max rel 0). The new path builds the same spaces by the
kernel formulas of `minimal_kan.basis` in the stable local frames; the columns agree with core to <= 5e-15.
The plain frames lose accuracy ~eps/(lambda h)^2 at small lambda h, which is why the stored machine-level
errors grow with n (1e-14 at n = 80) and the fresh ones do not.

## Criterion 3 -- rank-deficient designs: none
All designs are well conditioned: cond2 <= 59.2 over all 405 matrix cells (max at poly1d x T(g=8), n = 5);
no cell is compared by outcomes only for rank deficiency. The 28 cells above are compared by outcome under the
rounding rule (`docs/reproduce-paper-ml.md` §4: errors 1e-16...1e-12 in E0 -- compare by order of magnitude).

## Not changed
`historical external manuscript source (not included)/E0/` (script, raw, tables), `historical external manuscript source (not included)/common/` and `tools/reproduce_paper.py` are untouched;
they are removed in phase 5. The raw cells stay in place (`task_params.legacy_raw`).

## Author's decision (2026-11-11)

Values below the absolute threshold 1e-12 are compared by outcomes and verdicts, not at rel 1e-6: there the old
unstable T/H chain formulas carry noise ~eps/(lambda h)^2 (up to 1e-14) and the new stable basis ~1e-15. The 28 such
cells are listed above; above the threshold every value agrees within rel 2.5e-8.
