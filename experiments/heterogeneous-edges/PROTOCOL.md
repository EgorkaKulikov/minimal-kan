# heterogeneous-edges (former E12): different generating spaces on the edges of one layer

E12 has no separate frozen protocol file among the author's working protocols (not published; README-p8 lists E12 only among the
rerun experiments); its plan was an internal document written before the runs, and its design is the docstrings
and code of the former scripts `historical external manuscript source (not included)/E12/scripts/run_e12_hetero.py` (main run),
`run_e12_revision.py` (revision after validation: B-1, M-2, M-3) and `run_e12_scan_all_n.py` (scan over all n,
table tab:e12-scan); see also `docs/reproduce-paper-ml.md` §3 and `docs/implementation-notes.md` (heterogeneous
edges, L-22...L-27). This page restates that design; it adds no hypotheses.

## Question (run_e12_hetero.py, docstring)
The former layer required one generating function for the whole layer (assumption A7, introduced for
one-factor comparisons). The construction of minimal splines does not need it. Measured: is there a gain from
lifting the restriction?

Main quantity E_0: direct linear least squares for a one-layer network of width d -> 1. The layer output is
sum_i sum_j c_ij omega_j^(i)(u_i), linear in the coefficients; the design is [A_1 | ... | A_d]. Gradient training
is excluded (except the explicitly marked pilot H-B).

## Design (as run)
- Inputs u in [-1, 1]^d, uniform random samples: fit 6000 points (seed 20240101), validation 6000 (20240102),
  test 20000 (20240103). Minimum-norm solution (gelsd): the constant lies in every edge space, so the rank is
  d - 1 below the number of columns for every configuration. Error: relative L2 on the test sample.
- Targets (shape parameters fixed by the plan, not tuned to the outcome: gamma* = 2, gamma*(b - a) = 4 < 2 pi;
  kappa* = 2), additive, normalised by the exact sup norm:
  mix2 = rho_T(u1) + rho_H(u2) (components from different spaces); mix3 = rho_T + rho_H + rho_B (three
  families in one layer); control same2 = rho_T(u1) + rho~_T(u2) (both in one space); control none2 =
  1/(1 + 25 u1^2) + 1/(1 + 16 u2^2) (outside all spaces).
- Edge configurations: hetero (matched per coordinate; B where there is no oracle), uni-T, uni-H, uni-B,
  hetero-wrong (the same families rolled against the components), hetero-TH (forced different spaces T, H, B
  independent of the target -- added to the plan before the main run, because for the homogeneous targets
  'hetero' coincides with a uniform configuration). n in {10, 20, 40}; every edge passes the gate first.
- Criteria of the plan for H-A (mix2, mix3): (1) hetero < 1e-12 at every n; (2) best uniform > 1e-4 at n = 10;
  (3) uni-B within 10x of the best uniform at n = 10. Controls: hetero-TH >= best uniform (same2, none2); the
  ratio is not computed when the denominator is at the machine floor (1e-13).
- Stability: mix2, same2 x {hetero, uni-T, uni-B} at n = 20 on other fit samples (seed + 1, + 2) and sizes
  (3000, 12000).
- H-C: choice of the edge spaces from data (d = 2, n = 20): exhaustive scan of 9 x 9 combinations
  (B; T_g, g in {1, 2, 3, 4}; H_k, k in {1, 2, 3, 4}) by the validation error; the target structure is not used.
- H-B pilot (training; depends on the epoch budget; not a main result): target add_harm = rho_T(u1) + rho~_T(u2)
  (both in V_T, NOT mix2), widths [2, 2, ..., 2, 1], L in {1, 2, 3, 4}, schemes uni-T / uni-B / hetero (T on
  the first and last layer, B inside); n = 10, Adam lr 1e-2, 2000 full-batch epochs, seeds 1, 2, 3.
- Revision (run_e12_revision.py): B-1 extension in n up to 320 (gap instead of "independent of n") and its
  cause (reproduction residual of the generating function, gate metric Q4); M-2 dense scan of uniform spaces
  (T and H with shape 0.25 ... 6.00, step 0.25, plus B: 49 variants) to take the truly best uniform; M-3 spread
  within one implementation (3 fit seeds x 3 fit sizes) and the cross-implementation note of the validator.
- run_e12_scan_all_n.py: the M-2 scan at n = 10 ... 320 (table tab:e12-scan).

## Published outputs
`historical external manuscript source (not included)/E12/raw/E12-hetero.{json,txt}`, `E12-revision.{json,txt}`, `E12-scan-all-n.json`; tables
`table-e12-hetero.tex`, `table-e12-scan.tex`, `table-e12-select.tex`.
