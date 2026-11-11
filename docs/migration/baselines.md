# Migration: competitors and baselines → `minimal_kan.baselines`

One implementation per competitor family. Every former copy is reproduced by the new code with
explicit options; the parity tests in `tests/library/baselines/` check, on fixed seeds, equal
parameter counts and values, outputs ≤1e-12 and equal gradients. Old modules are not changed yet
(their switch to `baselines` is step 1b-4).

## Correspondence

| Former class / function | New code |
|---|---|
| `core.competing_bases.FourierEdgeBasis(n, a, b)` | `structured_basis("fourier", n, a, b)` = `FourierBasis.from_n_basis(n, a, b, order="sin_cos", input_map="unit", clamp=True)` |
| `core.competing_bases.SineEdgeBasis` | `structured_basis("sine", …)` = `SineBasis(n, a, b, input_map="unit", clamp=True)` |
| `core.competing_bases.ChebyshevEdgeBasis` | `structured_basis("chebyshev", …)` = `ChebyshevBasis.from_n_basis(n, a, b, input_map="unit", clamp=True)` |
| `core.competing_bases.StructuredKANLayer`, `StructuredKAN`, `equalize_budget` | `structured_kan_layer`, `structured_kan`, `equalize_budget` (→ `EdgeKANLayer(init="normal", init_std=σ/√n_basis, base="silu_clamped", base_bound="xavier")`, `EdgeKAN`) |
| `kan2.competitors.ChebyshevBasis(deg, a, b)` | `kan2_chebyshev` = `ChebyshevBasis(deg, a, b, input_map="affine", cast_input=True)` |
| `kan2.competitors.FourierBasis(K, a, b)` | `kan2_fourier` = `FourierBasis(K, a, b, input_map="affine", constant=True, order="cos_sin", cast_input=True)` |
| `kan2.competitors.GaussianRBFBasis(m, a, b, width)` | `kan2_rbf` = `GaussianRBFBasis(m, a, b, width, cast_input=True)` |
| `kan2.competitors.CubicBSplineBasis(n, a, b)` | `kan2_cubic_bspline` = `BSplineBasis(n, 3, a, b, method="cardinal", cast_input=True)` |
| `kan2.competitor_nets.BasisKANLayer(n_in, n_out, basis, init_scale, seed)` | `basis_kan_layer` = `EdgeKANLayer(init="randn_per_input", seed=…)`; `coeffs[p]` → `coef[:, p, :]` |
| `kan2.competitor_nets.MLP(widths, act="tanh")`, `mlp_param_count`, `mlp_width_for_budget` | `MLP(widths, act)` (no default `act`), `mlp_param_count`, `mlp_width_for_budget` |
| `bench.baseline_kan.BSplineBasis(G, k, a, b)` | `BSplineBasis(G, k, a, b, clamp=True)` (Cox–de Boor) |
| `bench.baseline_kan.BSplineKANLayer`, `BSplineKAN` | `bspline_kan_layer`, `bspline_kan` |
| `bench.grant_bench.edges_own.RBFLayer` | `rbf_layer` (LayerNorm → `input_norm`; parameter names `layernorm.*` → `input_norm.*`) |
| `bench.grant_bench.edges_own.ChebLayer` | `cheb_layer` = `ChebyshevBasis(deg, input_map="tanh"/"linear", scale=a)` + `EdgeKANLayer(init="randn")` |
| `bench.grant_bench.edges_own.FourierLayer` | `fourier_layer` = `FourierBasis(G, input_map="identity", omega=w0, constant=False)` + bias |
| `bench.grant_bench.edges_own.MLP(widths, act="silu")`, `Stack`, `mlp_param_count` | `MLP(widths, act)`, `EdgeKAN(layers)`, `mlp_param_count` |
| `bench.grant_bench.sparse_bspline.bspline_sparse`, `SparseBSplineLayer` | `bspline_sparse`, `SparseBSplineLayer` (same code; fused kernel `baselines/_local_fused.py`) |
| `bench.grant_bench.edges_ext.PykanNet`, `EffKANNet` | `PykanNet`, `EffKANNet` (lazy import, extra `bench`) |
| T-ML-12c `compute12c.ChebVecLayer(n_in, n_out, deg, a, use_tanh)` | `cheb_vec_layer` = `ChebyshevBasis(deg, method="trig", input_map="tanh")` |
| T-ML-13 `t13core.MLP(n_in, depth, width, act)`, `mlp_width` | `MLP.from_depth(n_in, depth, width, act, squeeze_output=True)`, `mlp_width_for_budget(…, max_width=399)` |

## Differences found between the former copies

These are real differences of the compared models, not of the code style; each is now an explicit
option and must be stated when results of different experiments are put side by side.

1. **Input map of Chebyshev/Fourier** (four variants): `unit` s = 2(t−a)/(b−a)−1 (core),
   `affine` s = (2t−a−b)/(b−a) (kan2; equal to `unit` in exact arithmetic, differs by rounding),
   `tanh` s = tanh(x)/a (ChebyKAN in grant bench, ChebVecLayer — a different function space on the
   real line: no domain, saturating), `identity` (FourierLayer: raw x with frequency w0).
2. **Fourier column order and size**: core `[1], sin…, cos…` with K = n_basis//2 and a constant only
   for odd n_basis; kan2 `1, cos…, sin…`, always a constant, n_basis = 2K+1; FourierLayer
   `cos…, sin…` without constant but with a per-output bias.
3. **Clamping**: core bases and `bench.baseline_kan` clamp to [a, b] and count the clamped fraction;
   kan2 bases and the grant-bench layers do not clamp (Chebyshev grows outside, RBF decays).
4. **Chebyshev evaluation**: recurrence (core, kan2, ChebLayer) vs cos(k·arccos s) with s clamped
   to [−1, 1] (ChebVecLayer, T-ML-12c timing control); the latter has no derivatives.
5. **Initialisation**: core `normal_(0, σ/√n_basis)` (global bases) and `normal_(0, σ)` (B-spline),
   with a generator in `reset_parameters`; grant bench `std·randn` from the global RNG
   (ChebyKAN: 1/(n_in(deg+1)); FourierKAN: second draw / (√n_in·k²) or /(√n_in·√G); RBF: 0.1);
   kan2 per-input `init_scale·randn` from `Generator().manual_seed(seed)`.
6. **Base branch**: core and `bench.baseline_kan` use silu of the input clamped to [a, b] with a
   Xavier bound √(6/(n_in+n_out)); grant-bench RBF uses silu of the raw input with bound 1/√n_in;
   ChebLayer, FourierLayer, kan2 layers have none. FourierLayer has a bias.
7. **RBF**: centres on (−2, 2) by default in RBFLayer vs [a, b] in kan2; FastKAN LayerNorm on the
   basis input only for n_in > 2 (grant bench).
8. **MLP**: default activation `tanh` (kan2) vs `silu` (grant bench); T-ML-13 returns a scalar
   output. The new `MLP` has no default activation. Width search: kan2 searches up to 100000 and
   breaks at the first width reaching the budget; T-ML-13 takes the minimum over widths 1..399 —
   the same width whenever the budget is reachable below 400.
9. **Cubic B-spline**: kan2 cardinal closed form (with derivatives) vs Cox–de Boor (values only);
   equal on [a, b] to ≤1e-12 (tested); outside [a, b] they are not compared (the former
   `bench.baseline_kan` clamps, kan2 does not). Sparse B-spline (T-ML-12c control) clamps.
10. **Rounding-level only**: ChebVecLayer divided by n_in(deg+1), the new code multiplies by the
    reciprocal — coefficients agree to ~1e-16 relative, not bitwise.
