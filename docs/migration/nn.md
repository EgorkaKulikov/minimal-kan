# Migration: KAN layers and networks → `minimal_kan.nn`

`minimal_kan.nn` is one implementation of the former `core` and `kan2` layers, built on
`minimal_kan.basis`. Both former variants are reproduced exactly (same seed → same output ≤ 1e-12,
same number of trainable parameters; `tests/library/nn/test_nn_equivalence.py`). The old modules are
left unchanged in phase 1b-3; they become wrappers in phase 1b-4.

## Old → new

| Former symbol | New symbol | Notes |
|---|---|---|
| `kan2.edge_spec.EdgeSpec`, `edge_grid`, `group_edges`, `PARAMS` | `nn.EdgeSpec`, `nn.edge_grid`, `nn.group_edges`, `nn.PARAMS` | same fields; `EdgeSpec.n_basis` added |
| `core.kan_layer.MinimalSplineKANLayer(n_in, n_out, cfg, use_base, base_fun, sigma_c, basis, generating, init)` | `nn.KANLayer(n_in, n_out, edges, base=…, base_clamp=True, base_init="xavier", init=InitConfig("coef"|"function", sigma))` | `cfg` (BasisConfig or n_in configs) → `EdgeSpec` (one or n_in); `generating` → `EdgeSpec.generating`; `basis` sharing → `basis_cache` |
| `kan2.layers.KANLayer2(n_in, n_out, edges, residual)` | `nn.KANLayer(n_in, n_out, edges, base="silu" if residual else None, base_clamp=False, base_init="normal", init=InitConfig("coef", 0.1, layout="group"))` | `_eval(z, d)` → `derivative(z, d)` (public) |
| `core.kan_model.MinimalSplineKAN(widths, cfg, use_base, sigma_c, share_basis, init)` | `nn.KAN(widths, edges, base=…, init=…, share_basis=True)` | per-layer configs → per-layer `edges` |
| `kan2.layers.KAN2(widths, edges_per_layer, residual)` | `nn.KAN(widths, edges, base=[…per layer…], base_clamp=False, base_init="normal", init=InitConfig("coef", 0.1, layout="group"))` | |
| `core.kan_linear.KANLinear` | `nn.KANLinear` | same signature (efficient-kan positional prefix + `family/gamma/p/q/use_base`) |
| `core.init_schemes.InitConfig`, `reference_functions`, `project_to_basis`, `INIT_SCHEMES` | `nn.InitConfig` (+ field `layout`), `nn.reference_functions`, `nn.project_to_basis`, `nn.INIT_SCHEMES` | `project_to_basis` accepts `(T, E)` or `(T, n_out, n_in)` values and bases with `dense()` |
| `kan2.layer_ops.contract`, `silu_d` | `nn._ops.contract`, `nn._ops.silu_d` | internal |
| `kan2.layer_ops.LayerInspectMixin` methods | `nn.KANLayer` methods | `coefficients`, `nodal_values`, `nodal_points`, `lam_matrix`, `init_from_function`, `n_trainable` |
| `MinimalSplineKANLayer.edge_functions`, `clip_fraction`, `describe_edges`, `edge_config` | `KANLayer.edge_functions`, `clip_fraction`, `describe_edges`, `edge_spec(q, p)` | `coef` is a read-only alias of `coefficients()` |
| `core.init_schemes.check_shape_differentiability` | not moved | shape-parameter tooling goes to `minimal_kan.fit` (1b-2) |

## Differences between the former core and kan2 layers (now explicit options)

| Aspect | core `MinimalSplineKANLayer` | kan2 `KANLayer2` | Option in `nn.KANLayer` |
|---|---|---|---|
| Base term | `w_b · base_fun(z)`, `use_base=False` by default, any module | `w · silu(z)` if `residual` | `base=None \| "silu" \| nn.Module` |
| Input of the base term | clamped to [a, b] | raw z | `base_clamp=True/False` |
| Init of the base weights | Xavier uniform ±√(6/(n_in+n_out)) | N(0, σ²) | `base_init="xavier"/"normal"` |
| Init of coefficients | one N(0, σ²) tensor (n_out, n_in, N) in (q, p, j) order, or `'function'` (projection of a common g_0) | N(0, σ²) group by group | `InitConfig(scheme, sigma, layout="edge"/"group")` |
| Parametrisation | coefficients only | `coef` or `nodal` (c = Λv, Λ rebuilt after shape steps) | `EdgeSpec.param` |
| Heterogeneous edges | one config per input; common [a, b] and N required | any n_out × n_in matrix of specs, own grids | `EdgeSpec` matrix (the core restrictions are not imposed) |
| Derivatives in the input | not provided | `_eval(z, d)`, d ≤ 2 | `derivative(z, d)` |
| Evaluation | dense or sparse einsum over (n_out, n_in, N) | sparse contraction, 3 values per point | sparse contraction (kan2 path) |
| Clamp statistics | per basis, aggregated in the model (`'shared'`) | per basis | per layer (`clip_fraction`); `KAN.clip_fractions` keeps the `'shared'` key with `share_basis=True` |
| Float64 check | BasisConfig requires float64 | float64 tensors | float64 throughout (inputs are converted) |

The `'function'` init with heterogeneous grids: g_0 is the same trigonometric series in the
normalised variable of each edge interval, scaled to std σ over that interval (core requires one
interval per layer, where this is the former behaviour exactly).

## Temporary dependencies (phase 1b-4)
`nn.edge_spec` and `nn.layer` import `minimal_kan.kan2.qi` (quasi-interpolation for `'nodal'` and
`init_from_function`); marked `TODO: switch to minimal_kan.fit in 1b-4`.
