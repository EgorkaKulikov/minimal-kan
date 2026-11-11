# Public API

Install with `pip install -e .`; everything below is importable from the package, nothing has to be
added to `PYTHONPATH`. `minimal_kan.bench` is the test bench of the ML paper and is not a public API.

## `minimal_kan.core` — minimal-spline edges on a uniform grid

| Name | Description |
|---|---|
| `BasisConfig` | configuration of a basis: family (`B`/`T`/`H`/`EP`/`ET`), `n`, `[a, b]`, shape parameters |
| `MinimalSplineBasis(cfg)` | basis values `basis(t) -> (..., n+2)`, sparse `basis_sparse(t) -> (vals, idx)` |
| `GeneratingFunction`, `PolynomialGenerating`, `TrigonometricGenerating`, `HyperbolicGenerating` | generating vector functions (classical frames) |
| `LocalTrigGenerating`, `LocalHypGenerating` | well-conditioned frames used by default |
| `make_generating(cfg, stable=True)`, `make_generating_stable(cfg)` | factories of generating functions |
| `run_gate(cfg)`, `GateReport`, `GateRejected` | admission check of a configuration |
| `MinimalSplineKANLayer(n_in, n_out, cfg)` | KAN layer; `cfg` may be one config or one per input edge |
| `MinimalSplineKAN(widths, cfg)` | multilayer network |
| `KANLinear(in_features, out_features, grid_size, ...)` | drop-in replacement for `efficient_kan.KANLinear` (quadratic only: `spline_order=2`), with `regularization_loss()` and exact `refine(new_grid_size)`; `update_grid` is intentionally absent |
| `InitConfig` | initialisation schemes of the layer coefficients |
| `lsq_fit_edge(cfg, f)`, `lsq_sweep`, `LsqResult` | direct least-squares fit of one edge |

## `minimal_kan.kan2` — arbitrary generating functions and grids

See `minimal_kan.kan2.__all__` and [kan2.md](kan2.md): `GeneratingFunction`, `Poly`, `Trig`, `Custom`,
`Hyp`, `ExpPair`, `TExp`, `ExpTrig`, `MinimalSplineBasis(nodes, generating)` (`eval(t) -> (..., n+2)`,
`eval_sparse(t) -> (k, vals)`), quasi-interpolation `make_qi`, `QIOperator`, layers `EdgeSpec`,
`KANLayer2`, `KAN2`, competitor bases, `fit_edge`, `solve_linear_ode`, `evaluate`, and the modules
`grids`, `wronskian`, `reference_mp`.

## core and kan2: two implementations of the same basis

Both packages implement quadratic minimal splines; on a common uniform grid their basis values agree
to rounding (`tests/test_core_kan2_agreement.py`). They differ in scope and interface:

| | `minimal_kan.core` | `minimal_kan.kan2` |
|---|---|---|
| Grid | uniform, from `BasisConfig` | arbitrary nodes (Shishkin, geometric, ...) |
| Generating functions | B, T, H, EP, ET | the same plus `TExp` and `Custom` |
| Dense values | `basis(t)` | `eval(t)` |
| Sparse values | `basis_sparse(t) -> (vals, idx)` | `eval_sparse(t) -> (k, vals)` |
| Large shape parameters | T up to `gamma*h ~ 3`, H up to `kappa*h = 6` | T up to `2*pi - 0.05`, H up to `kappa*h ~ 100` |
| Used by | the ML paper (layers, gate, shape estimation, benches) | kan2 experiments, quasi-interpolation |

Use `core` to reproduce or extend the ML paper and for the efficient-kan-compatible `KANLinear`; use
`kan2` for non-uniform grids, large shape parameters or custom generating spaces. Merging the two into
one implementation is planned and not done yet.

## Deprecated modules

`minimal_kan.core`, `minimal_kan.kan2` and the competitor modules of `minimal_kan.bench`
(`baseline_kan`, `grant_bench.edges_own/sparse_bspline/edges_ext/local_fused`) are kept for the
existing experiments. Use `minimal_kan.basis`, `minimal_kan.nn`, `minimal_kan.fit` and
`minimal_kan.baselines` in new code; the status of every old module is in
`docs/architecture-migration.md`.
