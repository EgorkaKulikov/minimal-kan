# lsq-accuracy-ceiling (former E0): approximation ceiling without training

E0 was run in the first study of the minimal-spline layer. It has no separate frozen protocol file among the author's working protocols (not published); its design is the docstring and code of the former script
`historical external manuscript source (not included)/E0/scripts/run_E0.py` with the shared protocol helpers `historical external manuscript source (not included)/common/common.py`, and its
role is described in `docs/implementation-notes.md` (E0 = direct least squares without training, separation of
approximation from optimisation; §3.4, §5.4, L-13) and `docs/reproduce-paper-ml.md` §3. This page restates
that design; it adds no hypotheses.

## Question (run_E0.py, docstring)
Approximation power of the basis *without training*: the matrix target x basis by direct linear least squares.
Everything that concerns optimisation (initialisation, lr, epochs) is excluded, so E0 measures the pure
approximation power of the basis.

## Design (as run)
- One edge on [-1, 1]; least squares by `lstsq` (gelsd) on 4001 equispaced points; error = RMSE (and max)
  on an independent grid of 20011 points.
- Targets (on [0, 1], u = 2x - 1), normalised to sup = 1 on 20001 probe points (D-S14): poly1d, harm1d,
  harm1d_full, exp1d, exp1d_full, harm1d_detuned, harm1d_two_freq, mixed1d, runge1d.
- Bases: B; T_gamma, gamma in {2, 4*, 6, 8}; H_kappa = span{1, sinh kt, cosh kt}, kappa in {1.5, 3*, 4.5}
  (* = matched: gamma0 = 4, kappa0 = 3); external cubic B-spline reference of equal budget (G + 3 = n + 2).
  n in {5, 10, 20, 40, 80}. Every minimal-spline configuration passes the gate first, logged for every family
  (rejected configurations are excluded, never repaired).
- Prediction L4: the matched pairs (poly1d, B), (harm1d, T4*), (harm1d_full, T4*), (exp1d, H3*),
  (exp1d_full, H3*) are at machine precision (<= 1e-12) for every n.
- Gains G = E0(B) / E0(variant) with the machine-precision floor 1e-13 (A10).
- E0-gamma: target harm1d, T_gamma with gamma / gamma0 in {0.50 ... 2.00} (16 values), n in {10, 20, 40}:
  is exact knowledge of the target structure needed, or does closeness suffice?

## Published outputs
`historical external manuscript source (not included)/E0/raw/E0-matrix.json`, `E0-run.txt`; tables `table-E0-matrix.tex`, `table-E0-diagonal.tex`,
`table-E0-gamma-window.tex` (former `make_tables.py`, blocks T1-T3).
