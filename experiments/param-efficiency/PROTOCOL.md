# param-efficiency (former T-ML-12): parameters to a given accuracy

This experiment was declared and frozen before its full run under the ID **T-ML-12**. The binding protocol
is a chain of the author's working protocols (not published; written in Russian before the run);
this page only points to them and states the hypotheses in one place. Nothing here amends the protocol.

## Binding files (in order of precedence, later amends earlier)
- `T-ML-12-p8.md`, `T-ML-12b-p8.md`, `T-ML-12c-p8.md` -- original scheme;
- `T-ML-12-p9.md`, `T-ML-12b-p9.md` (selection 10 + 6, admissibility P-2, P-3), `T-ML-12c-p9.md`
  (P_eps, ratios, censoring table M3/M4), `T-ML-12d-p9.md`, `T-ML-12e-p9.md`;
- `T-ML-12-p10.md`, `T-ML-12e-p10.md` (ties m-b), `T-ML-12-p11.md`, `T-ML-12e-p11.md` (P grid, budget),
  `T-ML-12-p12.md` (resume M-A, rcond M-B, Holm family m1), `T-ML-12-p13.md` (stable T/H frames, c777ff5),
  **`T-ML-12-p14.md`** (headline hypothesis H12-B, secondary H12-G);
- addenda `T-ML-12L-p1.md`, `T-ML-12L-p2.md` (errors away from a kink / peak; recorded, not part of H12);
- outcome rule: `README-p14.md` (and earlier README-p*), README r4 rule.

## Question
How many parameters P does a one-layer additive model with minimal-spline edges (generating space and shape
selected per budget, `phi_hat`) need to reach a test RMSE eps in {1e-3, 1e-5}, compared with the same model on
other edge bases, all fitted by least squares with the same selection scheme?

## Hypotheses (T-ML-12-p14, quoted in substance)
- **H12-B (headline).** For each class-C target and eps, the cell compares phi_hat with the *best* of the
  local polynomial bases {B (quadratic B-splines), bspl3 (cubic B-splines)}: the rival is the base with the
  smallest rho = P_eps(base) / P_eps(phi_hat) among the non-excluded ones. Sign test over cells, Holm over
  eps (family 2, fixed); n <= 5 signed cells -> not testable (p = 1).
- **H12-G (secondary).** phi_hat against each global base {cheb, fourier, fourier_per, rbf} separately,
  Holm over eps within each base; Chebyshev with fewer than 7 cells -> not testable. Every outcome is
  reported, including losses; a win is labelled "secondary, no correction across bases".
- The earlier joint H12 (intersection-union over all bases, `-c-p9`) is computed and reported as superseded.

## Outcome rule (README r4)
win / loss by the sign test after the declared correction; equivalence if the median rho and its >= 95 %
sign-method CI lie in [0.8, 1.25] with >= 6 cells; ties in more than half of the cells -> "difference not
established"; otherwise "difference not established". The word "parity" is not an outcome.

## Design (as run)
24 targets (classes P, G, E, C = 12 mixed targets, A = 3 additive); 7 methods; P grid 8 ... 1536 (x2 for
two variables), sweep stops when eps = 1e-5 holds at the last three nodes for every final seed; selection
seeds 101-103, final seeds 1-10; declared rcond 1e-12. Run: 1870 node rows, commit 4317720 (r13 code);
raw rows `historical external manuscript source (not included)/T-ML-12/raw/L/full.jsonl`.
