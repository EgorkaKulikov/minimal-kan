# Protocol: coefficient vs nodal parametrisation of one edge (former EQ1)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Source protocol: the frozen experiment plan `archive/docs/kan2/plans/experiment-plan-EQ1.md` (sec. 2, 5, 7,
10/A-18, 11/A-19), the report `archive/docs/kan2/reports/results-EQ1.md` (sec. 7, verdicts) and the
reproducibility notes `docs/kan2/reproducibility/reproducibility-notes-EQ1.md` (amendments A-18, A-19, v2).
Nothing is restated here beyond the design actually run by the code.

Design (as run). One edge on [-1, 1], uniform grid n = 5, 10, 20, generating functions B = Poly and T2 = Trig(2).
Parametrisations: coef (c) and nodal values v with c = Lambda v for the QI operators theta, interp, schoenberg,
nodes. Targets f1 = sin 2t, f2 = e^t sin 5t, f3 = tanh 20(t - 0.3), normalised to sup = 1.
- part a: K = 2N (and K = N, 8N at n = 10), sigma 0 / 0.01 / 0.05, optimisers GD with own step 0.9*2/lambda_max,
  GD with common step, Adam lr 1e-2; init A (zero) and B (5 random seeds); 20000 steps; k_tol at dist <= 1e-6,
  stop at dist <= 1e-10 (A-18); eta factors 1.05 / 0.95 at f2; random 10 % and not-reached doubles to 40000.
- a-rankdef (A-19): cells with numerical rank G < N rerun, dist measured to the implicit limit c_R.
- part b: regularised minimisers by direct solves (l2, D1c, D2c on c; l2, Dv, D1v, D2v on v; R_Lambda pairs),
  mu in {1e-6, 1e-4, 1e-2}, mu chosen by validation; 108 GD controls.
- part c: K = N/2 (underdetermined), dist to c_R (+ kernel term for init B).

Verdicts (results-EQ1.md sec. 7, English translation): "H-Q1, rank-N variants | not refuted (threshold 1e-6 -- A-18;
denominator 60 -- A-19)"; "H-Q2(a), ratio ≥3 | refuted: 4/10 cells <3"; "H-Q2(c), step threshold (A-19) |
supported"; "H-Q3, c_R check (Q5-a) | supported at n=5, 10 … not reached at n=20 within 20000 steps";
"H-Q4, interp and nodes | supported"; "H-Q4, schoenberg | supported".
