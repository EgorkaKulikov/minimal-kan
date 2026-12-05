# input-derivatives (former T-ML-6): derivatives of a trained edge with respect to its input

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

This experiment was declared and frozen before its full run (2026-10-21) under the ID **T-ML-6** (r3).
The binding protocol is an author's working protocol (not published; written in Russian before the run); this page only points to it and restates the declared design in one place.
Nothing here amends the protocol.

## Binding files (later amends earlier)
- `T-ML-6.md` (r3) -- parts S, gate, D, supp; targets, variants, hypotheses H6(a)-(c), outcome rule, training,
  metrics; `T-ML-6.dead-ends.md` -- closed routes;
- `README-p5.md`, amendment **P-A**: reported point = state with the minimal TRAINING loss over the run;
- `T-ML-4-6-p5.md` (r5, after the pilot): part S -- reference mpmath (50 digits), formula vs mpmath and
  autograd vs mpmath <= 1e-10 max |d omega|, central differences <= 1e-8 unchanged, gate d/dt <= 1e-10 unchanged
  (the r3 bound autograd <= 1e-12 is not attainable in double at n = 20); the stop at tolerance is checked on
  the current TRAINING loss (stated for T-ML-4 there, applied to T-ML-6 by the reading "r6 M7" recorded in the
  docstring of `run_tml6_deriv.py`; the code of the published run, `PROVENANCE-full.diff`, `metric="train"`);
- `T-ML-4-6-p6.md` (r6): M8 -- the part S gate re-checked on 25 points per interval (mpmath on 3 of them);
- `README-p6.md` -- status and budget only;
- outcome rule of sign comparisons: README of the paper-ml protocols (`README.md`, p4 "Outcome rule").

## Declared design (quoted in substance from T-ML-6 r3)
- **Part S** (check of the implementation, no new claim): d omega_j / ds for T (gamma), H (kappa), EP (p, q),
  ET (mu, gamma); n in {5, 20}, 25 points per interval, all j including the boundary ones; against central
  differences eta in {1e-3, 1e-4, 1e-5}|s|, autograd and the mpmath reference.
- **Gate d/dt**: basis derivative (prop:edge (iii)) against autograd <= 1e-10, every family and n, boundary
  intervals reported separately. If S or the gate fails -- stop.
- **Part D question**: does d g / dt of a trained edge keep the value-matching law (E0/E4)?
  Targets (12; t in [-1, 1], sup-norm 1, f' analytic): f_T = sin(3t + 0.4); six detunings
  sin(3(1 + delta)t + 0.4), delta in +-{5, 20, 35} %; f_H = sinh 3t; f_EP = 0.3 + e^{-t} - 0.6 e^{-3t};
  f_ET = e^{-t} sin(1.4t + 0.4); runge 1 / (1 + 25t^2); mixed 0.4t^2 + sin(4t + 4) + 0.3 sinh 3t.
  Variants (7): B, T (gamma = 3), H (kappa = 3), EP (1, 3), ET (1, 1.4); controls Chebyshev and cubic B-splines
  (C^2 -- control, not an equal rival). L = 1, [1, 1], no base branch; n in {5, 10, 20, 40}; |lambda| h <= 2.
- **Hypotheses (before the run).** H6(a) f in V_phi (f_T, f_H, f_EP, f_ET): e' at noise level -- verification,
  not in any win test. H6(b) 6 detunings x 4 n = 24 cells, phi = T against B: confirmed on a win, refuted on a
  loss. H6(c) runge, mixed (8 cells): equivalence expected; "confirmed" is not used.
- **Outcomes** (common rule): cell (target x n) = median of e' over seeds, r = e'_B / e'_phi; win / loss -- sign
  test p < 0.05; equivalence -- median r and its 95 % interval inside [0.8, 1.25]; otherwise "difference not
  established".
- **Training**: Adam, lr 1e-2, full batch, float64, loss on values only; stop at tolerance 1e-12 or 20000 epochs,
  doubling to 40000 on seeds 1-2. Seeds 1-5 (L = 1), 1-10 (L = 2). Ceiling: least squares on the values.
- **Metrics**: e' = ||g' - f'||_2 / ||f'||_inf on 2000 interior points; noise_floor = max_n e' of LSQ for
  f in V_phi (measured outside the compared runs).
- **Supp** (descriptive, no hypothesis): L = 2, network [2, 5, 1], comp2d_harm = sin(2(t1 + t2) + 4),
  e'_i for dN/dt_i on the 2000 test points, e' = max(e'_1, e'_2); seeds 1-10; declared reading in the docstring
  of `historical external manuscript source (not included)/T-ML-6/run_tml6_supp.py` (written before the run).

## Published outcome (stored `raw/analysis.json`, reproduced by `mkbench analyse`)
Part S and the gate passed; H6(b) win (20 of 24 cells, p = 1.5e-3, median r = 2.68); H6(c) difference not
established (median r = 0.87, interval [0.69, 1.04]).

## Future runs
`config.yaml` reproduces the published runs (stop on TRAINING RMSE, the rule of the protocol). New runs need no
legacy switch.
