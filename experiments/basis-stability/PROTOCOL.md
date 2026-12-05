# basis-stability (former E15): computational stability of the minimal-spline parametrisation

E15 was run in the first study of the minimal-spline layer and re-run on the published code (rerun2, 2026-10-23,
commit 52f7a0e, `historical external manuscript source (not included)/E15/raw/PROVENANCE-rerun2-E15-stability.json`, `PROVENANCE-rerun2-E15-scale.json`).
It has no separate frozen protocol file among the author's working protocols (not published; it is cited there only as the source
of the axis "stability of computations", `coverage-p8.md` row 5); its design is the docstrings and code of the
former scripts `historical external manuscript source (not included)/E15/scripts/run_e15_stability.py` and `run_e15_scale.py`, and its role is in
`docs/reproduce-paper-ml.md` (row E15: "conditioning versus the dimensionless shape scale; working ranges").
This page restates that design; it adds no hypotheses. Status of the results: numerical observation.

## Question (docstring of run_e15_stability.py)
The axis "stability of computations" of the comparison with the B-spline parametrisation was present only as
engineering thresholds without numbers. Measured: conditioning (Gram and design matrices), closeness to
degeneration (normalised denominators), actual loss of accuracy (partition of unity TOGETHER with the
reproduction of the generating space), the bounds of the working range in the dimensionless shape parameter, and
the effect of moving the origin. Methodological warning: the partition of unity holds automatically when
[phi]_0 = 1 and is therefore a false-positive indicator (it passes on a substituted basis too); everywhere
`pou_err` is accompanied by `repro_err`, the residual of reproducing the NONTRIVIAL elements of the space.

## Setting
[-1, 1], float64, uniform grid, n in {5, 10, 20, 40, 80}; families B (phi = (1, t, t^2)), T_gamma, H_{kappa,kappa};
the family comparison is one-factor: gamma*h = kappa*h = 0.4 for T and H. Reference: classical B-splines of
order 2 and 3 by the Cox--de Boor recursion (an independent implementation). Thresholds are those of the gate
contract (not chosen by the measurement): partition of unity, reproduction, C^1 jump 1e-11, support 1e-12,
check grid 40 n points; Gram matrix by 8-point Gauss--Legendre per interval.

## Blocks of run_e15_stability.py
1-2. Families x n: cond Gamma, cond A, delta_min, Delta_min, eps_PU, eps_phi (table tab:e15-stability).
3. Scan in the shape parameter up to the first failure (T: 19 values incl. pi, 4pi/3, 9pi/5, 2pi; H: 16 values).
4. Scale invariance: at fixed gamma*h the indicators do not depend on n (spread of den_min over n).
5. Moving the origin for H_{k,k} (kappa in {1, 2, 5, 10, 20, 50}, n in {10, 40}): two computations of one basis;
   for p != q the space is not shift-invariant and "moving" gives another basis (checked by direct comparison of
   values, not by the partition of unity) -- table tab:e15-shift.
6. Control in 50-digit mpmath of the reproduction residual of H at kappa*h in {2, 3, 4, 5}.
7. Working range: lower bound (reproduction <= 1e-11), upper bound (increasing pass 0.1..12 up to the first
   failure, not bisection -- the predicate is non-monotone near gamma*h in pi Z), bound of nonnegativity.

## Blocks of run_e15_scale.py (supplementary)
A. Gram conditioning versus the shape scale (0.2..5) for B, T, H, n in {10, 40, 80} (table tab:e15-scale): the
   claim "families indistinguishable" holds only at small scale; the dependence is non-monotone.
B. Upper bound at two tolerances on the C^1 jump, 1e-11 and 1e-10, with the limiting indicator (tab:e15-range;
   this table overwrote the range table of the stability script).
C. Reproduction residual far beyond the upper bound (is the bound a tolerance bound or a failure of the
   construction?).
D. Window near pi with step 0.005, and exact pi vs truncated 3.1416 vs 2pi.
E. Number of basis functions at equal n (n + 2 vs B-splines k = 2, 3).
