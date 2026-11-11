# Architecture migration: `core` / `kan2` -> `minimal_kan.basis`

Phase 1a of the restructure (plan: one basis hierarchy). Status per symbol.

| Old symbol | New symbol | Status |
|---|---|---|
| `kan2.generating.{GeneratingFunction, Poly, Trig, Custom}` | `basis.generating.*` | moved; `kan2.generating` re-exports |
| `kan2.families.{Hyp, ExpPair, TExp, ExpTrig}` | `basis.generating.*` (code in `basis/_families.py`) | moved; re-export |
| `kan2._phi.ephi` | `basis._phi.ephi` | moved; re-export |
| `kan2.grids.*` | `basis.grid.*` | moved; re-export |
| `kan2.wronskian.*` | `basis.checks.*` | moved; re-export |
| `kan2.basis.MinimalSplineBasis` | `basis.MinimalSplineBasis` | moved; re-export. New: `sparse() -> (idx, vals)`, `dense()`, `to_dense`, `uniform()`, clamp accounting + RuntimeWarning > 1 % (as core) |
| `kan2.reference_mp.*` | `basis.reference.*` | moved; re-export |
| `core.generating_local.{LocalTrigGenerating, LocalHypGenerating, local_frame_phi}` | `basis.LocalTrig`, `basis.LocalHyp`, `basis.local_frame_phi` | copied into `basis` (same numerics); **core keeps its classes** (see below) |
| `core.generating_exp.{ExponentialGenerating, DampedTrigGenerating}` | `basis.ExpRates`, `basis.DampedTrig` | copied; **core keeps its classes** |
| `core.minimal_spline_basis.{GeneratingFunction, PolynomialGenerating, TrigonometricGenerating, HyperbolicGenerating}` | `basis.{GeneratingFunction, Poly, Trig, Hyp}` | **kept** (not yet wrappers) |
| `core.MinimalSplineBasis`, `BasisConfig`, `make_generating`, `gate` | `basis.MinimalSplineBasis` + `basis.checks` | **kept** |

Why core is not a wrapper yet. `core.MinimalSplineBasis` evaluates by the chain formulas
d_j, a_j^N, wj_left/center/right of the first paper; `basis.MinimalSplineBasis` by interval kernels.
Both give the same space, but values differ at rounding level (agreement test: <= 1e-12, not bitwise),
and the published tables (T-ML-11/12/13 via `reproduce_paper`) are byte-compared with stored copies.
Switching core to the kernel path is phase 1b: it needs the rerun-sample check (rel. 1e-6, same
verdicts) agreed in the plan, not byte identity. Core generating classes subclass core's own
`GeneratingFunction` (dtype argument, `dphi_ds`, gate checks by class name), so making them subclasses
of `basis.GeneratingFunction` is done together with that switch.

## Phase 1b-4: old modules on the new subpackages (status)

Parity is checked against frozen copies of the former code in `tests/library/legacy/mk_legacy/`
(`tests/library/legacy_wrappers/`, `tests/library/{nn,baselines}`), not against the wrappers
themselves. `reproduce_paper --target all`: 26 compared outputs, no differences.

| Old module | New | Status |
|---|---|---|
| `kan2.{generating,families,grids,wronskian,basis,reference_mp,_phi}` | `basis.*` | alias (1a) |
| `kan2.qi`, `kan2.lsq` | `fit.qi`, `fit.lsq` | alias (same module object) |
| `kan2.edge_spec` | `nn.edge_spec` | alias |
| `kan2.layer_ops` | `nn._ops` (`contract`, `silu_d`) | wrapper; `LayerInspectMixin` is an empty stub (methods live in `nn.KANLayer`) |
| `kan2.layers.KANLayer2`, `KAN2` | `nn.KANLayer` (base 'silu' unclamped, normal init, group layout) | wrapper; residual weight registered as `w_base`, `w` is a property (same parameter order) |
| `kan2.competitors.*` | `baselines` (affine map, cast_input) | wrapper subclasses |
| `kan2.competitor_nets.BasisKANLayer`, `MLP` | `baselines.EdgeKANLayer` (randn_per_input), `baselines.MLP` | wrapper; `coeffs[p]` = view `coef[:, p, :]` |
| `core.competing_bases.*` | `baselines` (unit map, clamp) | wrapper subclasses |
| `bench.baseline_kan.*` | `baselines.BSplineBasis(clamp=True)`, `EdgeKANLayer`, `EdgeKAN` | wrapper subclasses |
| `bench.grant_bench.edges_own.*` | `baselines.factories.{rbf,cheb,fourier}_layer`, `EdgeKAN`, `MLP` | wrapper; layers get class `EdgeLayer` (former names `feats`, `layernorm`) |
| `bench.grant_bench.sparse_bspline` | `baselines.bspline` | re-export |
| `bench.grant_bench.edges_ext`, `local_fused` | `baselines.external`, `baselines._local_fused` | alias |
| `core.{kan_layer,kan_model,kan_linear,init_schemes,lsq_fit,shape_estimation,shape_derivative}` | `nn`, `fit` | **left, not switched yet** (time budget of 1b-4); equivalence ≤1e-12 already tested in `tests/library/{nn,fit}` |
| `core.{minimal_spline_basis,gate,generating_local,generating_exp}` | `basis` | **left**: chain formulas vs kernels agree ≤1e-12, not bitwise; switching needs the rel. 1e-6 / same-verdict check of every core-based experiment (E-series not covered by reproduce_paper) |
| `core.{training,targets}` | — | left (bench material, phase 2) |

State-dict compatibility: kan2 layers rename `w` → `w_base`; core competing bases and
`bench.baseline_kan` no longer store clamp counters as buffers (`basis._clip_count`,
`basis._total_count` are plain attributes), and `edges_own.RBFLayer` stores LayerNorm as
`input_norm.*`. No experiment in the repository loads saved state dicts across versions.
