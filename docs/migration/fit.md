# Migration: `minimal_kan.fit`

`minimal_kan.fit` collects every fitting routine that works directly on the minimal-spline basis
(`minimal_kan.basis.MinimalSplineBasis`), with no neural-network layer involved. The older modules
stay unchanged for now; switching them to `fit` is the next step of the restructure.

## Old → new

| Old (module.symbol) | New (`minimal_kan.fit`) | Status |
|---|---|---|
| `core.lsq_fit.LsqResult` | `LsqResult` | same fields and `__str__` |
| `core.lsq_fit.lsq_fit_edge(cfg, f, n_fit, n_eval, basis, gate)` | `lsq_fit_function(basis, f, n_fit, n_eval, admissible)` | takes a basis instead of `BasisConfig`; gate → optional `admissible(basis) -> bool`; numbers agree ≤ 1e-12 (tests) |
| `core.lsq_fit.lsq_sweep(cfgs, f)` | `lsq_sweep(bases, f)` | list of bases |
| `kan2.lsq.{fit_edge, solve_linear_ode, design, evaluate, Reflected, rel_l2, rel_linf, deriv_error}` | same names | moved verbatim (docstrings translated); results identical (tests) |
| `kan2.qi.{QIOperator, make_qi, KINDS}` | same names | moved verbatim; imports the basis from `minimal_kan.basis`; Λ and points identical |
| — | `qi_fit(basis, f, kind)` | new helper: c = Λ f(τ) |
| `core.kan_linear.KANLinear.refine` (layer method) | `refine(basis, coef, new_grid)`, `refined_basis`, `is_nested` | basis-level; any batch of edges; uniform or arbitrary nested nodes |
| `core.shape_estimation.{ShapeRange, BoundedShape}` | same names | identical θ and values (tests) |
| `core.shape_estimation.ReparamTrigGenerating`, `ReparamHyperbolicGenerating` | `ReparamTrig`, `ReparamHyp` | subclasses of `basis.GeneratingFunction` with `h` and `ShapeRange`; basis values agree ≤ 1e-12 |
| `core.shape_estimation.make_reparam_generating(cfg)` | `make_reparam(family, lam, h)` | no `BasisConfig` |
| `core.shape_estimation.ShapeTrajectory` | `ShapeTrajectory` | same |
| `core.shape_derivative.{dbasis_dshape, edge_dshape}` | `dbasis_dshape(basis, t, name, deriv)`, `edge_dshape` | forward-mode AD of the basis instead of the explicit chain formula (see below) |
| `core.shape_estimation.{TrainableShapeKAN, two_stage_estimate, TwoStageResult, verify_gradient_path}` | — | not moved: they build networks (`core.kan_model`); belong to `nn` / bench |
| `core.shape_derivative.{dphi_ds, dbasis_dshape_sparse}` | — | not moved; `GeneratingFunction.dphi_ds` stays in `basis` for families that define it |

## Differences

1. **Gate.** `lsq_fit_function` has no built-in gate: `minimal_kan.basis` checks admissibility when the
   basis is built (Wronskian, degenerate steps); the extra gate of `core.gate` can be passed as
   `admissible`.
2. **Shape derivative.** `core.shape_derivative` evaluates the explicit formula eq:ds-omega of paper M
   on the chain of `core`. The new `dbasis_dshape` differentiates the evaluation of
   `MinimalSplineBasis` in forward mode (one pass, no finite differences). Both agree to ≤ 1e-12 on
   T and H_{κ,κ} (`tests/library/fit/test_fit_refine_shape.py`), and both agree with central
   differences. The explicit formula remains in `core` as an independent check.
3. **Refinement tolerance.** `REFINE_TOL = 1e-10` relative to max(1, max|g|), as in
   `core.kan_linear`; sample points: 6 interior points per new interval plus the nodes.
4. **ODE test.** The new test of `solve_linear_ode` checks identity with `kan2.lsq` and a relative
   L2 error below 1e-2 for −u'' + u = f with n = 24 (quadratic collocation).
