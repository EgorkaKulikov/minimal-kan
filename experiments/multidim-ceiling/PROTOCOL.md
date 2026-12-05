# multidim-ceiling (former E5): multivariate targets — ceiling without training and training

E5 was run in the first study of the minimal-spline layer and re-run on the published code (rerun2,
2026-10-23, `historical external manuscript source (not included)/E5/raw/PROVENANCE-rerun2-E5.json`). It has no separate frozen protocol file among the author's working protocols (not published; it is listed there only as part of the re-run stream V, `README-p8.md`,
`coverage-p8.md` row 4); its design is the docstring and code of the former script
`historical external manuscript source (not included)/E5/scripts/run_e5_multidim.py` with the shared helpers `historical external manuscript source (not included)/common/common_e56.py`, and its
role is described in `docs/reproduce-paper-ml.md` §3. This page restates that design; it adds no hypotheses.

## Question (run_e5_multidim.py, docstring)
Does the gain of the matched basis established in 1-D (9-11 orders at exact match) carry over to
multivariate dependences (RQ4, RQ8)? At L = 1 the KAN output is linear in all coefficients, so the ceiling is
computed by direct least squares without training: for additive targets it is the ceiling of the task
(kind 'exact-L1'), for separable and compositional ones the ceiling of the one-layer architecture ('arch-L1').

## Design (as run)
- Targets on [0, 1]^d (u = 2x - 1), normalised to sup = 1 (amplitudes before normalisation 1.0 ... 100.9;
  probe: 601 x 601 grid for d = 2, 400000 points (seed 991) plus the corners for d = 4): add2d_harm,
  add2d_poly, add2d_mixed, add4d_harm, sep2d_harm, sep2d_exp, comp2d_harm, comp2d_exp.
- Variants, n = 10: B; T_4* and T_8; H_3* and H_1.5 (* = matched); cubic B-spline reference of equal budget
  (G = n - 1). Every minimal-spline configuration passes the gate.
- Part 1, ceiling at L = 1: block design [W(x_1) | ... | W(x_d)], gelsd on 20000 points of [-1, 1]^d
  (seed 4041), RMSE on 40000 independent points (seed 9091).
- Part 2, gain on the ceiling G = E(B) / E(matched), floor 1e-13; matched family = first of T, H, B whose
  structural match level is 'exact' or 'approx'; add2d_mixed has none.
- Part 3, training: Adam, lr 1e-2, 1200 epochs, full batch, 1200 train / 3000 test points (data seed
  20240101), no base term, coefficient init N(0, 0.1^2), seeds 1, 2, 3; widths [d, 1] on all targets and
  [d, 2, 1] on sep2d_harm and comp2d_harm only. The reported error is the best test RMSE over checks every
  25 epochs (former `run_training`, metric chosen because Adam may drift away from the optimum).
- Part 4, separation of explanations (L = 1): G(training) on medians over seeds vs G(ceiling): ratio in
  [0.2, 5] and G(ceiling) > 3 -> approximation nature; G(ceiling) <= 3 -> no gain; otherwise divergence ->
  optimisation.
- Part 5: seed spread (min, median, max, max/min) of B and of the matched variant.

## Published outputs
`historical external manuscript source (not included)/E5/raw/E5-multidim.json`, `E5-multidim.txt`; tables `historical external manuscript source (not included)/E5/tables/table-E5-ceiling.tex`,
`table-E5-gain.tex` (former `make_tables_figures_e56.py`). Status of the results: numerical observations.

## Future runs
The training error is selected on test data (best test RMSE). This is kept only to reproduce the published
numbers; a new run should select on a validation split.
