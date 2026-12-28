# Public API

The library `minimal_kan` has four public subpackages; every name below is in the `__all__` of its
subpackage and is importable after `pip install -e .`. Signatures and details are in the docstrings.
The experiment base `minimal_kan_bench` is described in [experiments.md](experiments.md); its registries are
listed by `python bench/mkbench.py list`.

```python
from minimal_kan import basis, nn, fit, baselines
```

## PyTorch compatibility

The execution tests in `tests/library/test_torch_compatibility.py` were run on Linux CPU
with PyTorch 2.15.0+cu132. The package minimum is 2.13.0. CUDA cases are collected on
every run and skipped when CUDA is unavailable. GPU results have not been verified here.

| Mode | Coverage and limits |
|---|---|
| Eager | Quadratic basis values, first and second derivatives, layer coefficients, input and parameter gradients, and checkpoint reloads. Tests use a trainable trigonometric generator, SiLU and both coefficient and theta nodal parameters. |
| `torch.compile` | Full graph with the default backend, forward and backward compared with eager for a polynomial basis and a trigonometric coefficient layer. Construct and load modules before compiling. Dynamic nodal cache checks read scalar shape values in Python and can break a graph. |
| `torch.vmap` | Nested maps over inputs agree with direct batching for basis and coefficient layer values, derivatives and backward through values. Clipping still applies under transforms and compilation, but clipping statistics and warnings are disabled. |
| AMP | Training step through `KANLinear` with CPU bfloat16 autocast or CUDA float16 autocast and CUDA GradScaler. Only surrounding eligible operations use reduced precision. |

Construct on CPU, then move the module and input to the same device with `.to(device)`.
The device tests cover evaluation and training, including rebuilding nodal matrices after a load.
Fitting, refinement and benchmark scripts are outside this CUDA coverage. Eager clipping statistics
and nodal diagnostics can synchronize a GPU with the host.

`MinimalSplineBasis` and `KANLayer` accept float16, bfloat16, float32 and float64 inputs.
They promote inputs to float64 and return float64. As with `KANLinear`, module casts such as
`.half()` preserve floating parameters and buffers to avoid rounding knots and cached weights.
`KANLinear` converts the result back to the floating input dtype. Input gradients also use the
input dtype. Promotion cannot recover rounded input coordinates, and large derivatives can
overflow when cast back to float16. Use float64 inputs for closely spaced knots or sensitive derivatives.

Run `python -m pytest -q -rs tests/library/test_torch_compatibility.py` to check a local installation.

## `minimal_kan.basis`

Generating spaces, grids and the minimal-spline basis. `MinimalSplineBasis(nodes, generating)` gives the `n + 2` basis functions on the nodes `x_0 < ... < x_n`: `dense(t, deriv)` returns `(..., n+2)`, `sparse(t, deriv)` the three nonzero values and their indices; inputs outside `[a, b]` are clipped (`clip_fraction()`, a warning above 1 %). Shape parameters of the generating functions can be trainable (`trainable=True`).

Before calling `load_state_dict` on a basis or on a model containing one, construct the receiving
instance with the same grid as the checkpoint. Any supplied `x` and `x_ext` buffers must have matching
shapes and values, even with `strict=False`. A `KANLayer` also checks its edge routing and, in new
checkpoints, its edge grouping and nodal parametrisation. New checkpoints also record which bases
share a generator, including across layers in `KAN`. `KAN` checkpoints record sharing of residual
parameters and persistent buffers across layers as well. For legacy checkpoints, only the topology
information they contain is checked. A receiving `KAN` with shared residual parameters or persistent
buffers rejects `load_state_dict(assign=True)`, including when nested in another module and when loading
a legacy checkpoint. Use `assign=False` (the default) to preserve sharing. These checks require
materialized tensors and do not verify unrelated model settings. If loading fails, other parts of the
model may already have changed; retry with a fresh instance. After a failed `assign=True` load, also
read the checkpoint again, because PyTorch may have marked the in-memory state dictionary for assignment.

| Name | Kind | Description |
|---|---|---|
| `GeneratingFunction` | class | Base class: subclasses define phi() and, when available, closed-form kernels(). |
| `Poly` | class | B: (1, t, t^2), W = 2. |
| `Trig` | class | T_gamma: (1, sin gt, cos gt), W = -g^3. K_L = 2 sin^2(gu/2)/g^2. |
| `LocalTrig` | class | T_gamma in the frame (1, sin(gu)/g, 2 sin^2(gu/2)/g^2); same space as (1, sin gu, cos gu). |
| `Hyp` | class | H_{p,q}: (1, sh pt, ch qt), 0 < p <= q. |
| `LocalHyp` | class | H_{kappa,kappa} in the frame (1, sinh(ku)/k, 2 sinh^2(ku/2)/k^2). |
| `ExpPair` | class | EP_{p,q}: (1, e^{-pt}, e^{-qt}), 0 < p < q. W = -pq(q-p)e^{-(p+q)t}. |
| `ExpRates` | class | EP: phi = (1, f1, f2) spanning {1, e^{l1 t}, e^{l2 t}}; W != 0 everywhere. |
| `TExp` | class | TE_lambda: (1, t, e^{-lambda t}), W = lambda^2 e^{-lambda t}. |
| `ExpTrig` | class | ET: (1, e^{-at}cos bt, e^{-at}sin bt), a>=0, b>0. W = b(a^2+b^2)e^{-2at}. |
| `DampedTrig` | class | ET: phi = (1, e^{-mu t}cos(gamma t) - 1, e^{-mu t} sin(gamma t)), gamma > 0. |
| `Custom` | class | User-defined generating function: rho, sigma and their derivatives as callables. |
| `local_frame_phi` | function | phi^{(deriv)}(t) of the frame (1, s(gt)/g, 2 s^2(gt/2)/g^2), s = sin (hyp=False) / sinh (hyp=True). |
| `MinimalSplineBasis` | class | omega_j for nodes x_0<...<x_n (float64); outer steps h_{-1}=h_0, h_n=h_{n-1}. Property `is_static`: True if the generating space has no trainable parameters (matrices cached outside the autograd graph). |
| `to_dense` | function | Dense (..., n_basis) matrix from the sparse pair (idx, vals) of ``MinimalSplineBasis.sparse``. |
| `check_wronskian` | function | Check W on the extended grid (analytic for built-in families, numeric for Custom) and the degenerate steps. |
| `wronskian_values` | function | W = rho' sigma'' - sigma' rho'' at the points t. |
| `grid` | module | Grids: uniform, shishkin_left/right/both, geometric, random_perturbed, extend_nodes. |
| `reference` | module | mpmath reference for quadratic minimal splines (test oracle). |

## `minimal_kan.nn`

KAN layers and networks. `EdgeSpec(generating, n=..., param="coef" | "nodal")` describes one edge; `KANLayer(n_in, n_out, edges)` takes one spec, one per input or an `n_out x n_in` matrix, so edges of one layer may use different generating spaces and grids. With `param="nodal"` the edge is stored by its values at the points of a quasi-interpolation operator (`c = Lambda v`).

To install fitted coefficients for a `param="coef"` edge, fit on `basis = layer.edge_basis(q, p)`
and pass the resulting one-dimensional vector to `layer.set_edge_coefficients(q, p, c, basis=basis)`.
The method requires that exact basis object and `basis.n_basis` coefficients. It copies into the
existing parameter in place, without converting nodal values or coefficients from another basis.

With `base="silu", base_clamp=True`, the residual on edge `(q, p)` uses
`w_base[q, p] * SiLU(clamp(z_p, a_qp, b_qp))`, with that edge's own endpoints. Different
outgoing edges may use different intervals. Shared intervals retain the existing per-input
matrix-product path and checkpoint buffer shapes. With different intervals, the base module is
evaluated once per output row; custom stateful modules observe these separate calls.
With `base_clamp=False`, the residual uses the raw input; with `base=None`, it is absent.
Clamped residual derivatives use the interior derivative at either endpoint and zero strictly
outside, consistently with the autograd convention of `forward`.

A custom base module receives the full input in `forward`: it can mix coordinates or depend on
batch state. The supplied module is registered directly and its floating-point parameters and buffers
are converted in place to `float64`, the dtype of the residual input and weights. It must return a
`float64` tensor of the same shape. It is not part of the edge decomposition. For such a module, `edge_function`,
`edge_functions` and `KAN.layer_edge_functions` require `include_base=False` to inspect just the
spline edges. Without a base or with plain `nn.SiLU`, the default still returns the full edge functions.

| Name | Kind | Description |
|---|---|---|
| `EdgeSpec` | class | Edge function f in S(phi, nodes). |
| `PARAMS` | constant | edge parametrisations: "coef", "nodal" |
| `edge_grid` | function | EdgeSpec \| list of n_in specs (one per input) \| n_out x n_in matrix -> grid[q][p]. |
| `group_edges` | function | bases: basis_key -> (spec, [p]); groups: group_key -> (spec, [(q, p)]). |
| `KANLayer` | class | Minimal-spline KAN layer n_in -> n_out. Edges with the same basis and parametrisation form a group: `edge_slot(q, p)` -> (group, row) with coefficients `params[group][row]`, `edge_slots()` iterates ((q, p), (group, row)), `edge_basis(q, p)`, `group_basis(g)`, `group_tau(g)` (points of the quasi-interpolation operator of a 'nodal' group). |
| `BASE_INITS` | constant | initialisations of the base branch |
| `KAN` | class | Stack of KAN layers with widths (N_0, ..., N_L). |
| `KANLinear` | class | Minimal-spline KAN layer with the constructor signature of ``efficient_kan.KANLinear``. |
| `make_generating` | function | Generating function by family name: 'B' polynomial, 'T' (gamma), 'H' (p, q; q defaults to p). |
| `InitConfig` | class | Initialisation shared by all compared variants (the scale is NOT tuned per family). |
| `INIT_SCHEMES` | constant | initialisation schemes of the spline coefficients |
| `INIT_LAYOUTS` | constant | random-number layouts of the initialisation |
| `reference_functions` | function | g_0 on all edges, (T, n_out, n_in), each edge scaled to std ``cfg.sigma`` over t. |
| `project_to_basis` | function | Least-squares projection of g_vals (T, E) or (T, n_out, n_in) on a basis. |

## `minimal_kan.fit`

Fitting on the basis without network layers: direct least squares, least-squares collocation of linear ODEs, quasi-interpolation, exact refinement to a nested grid, bounded trainable shape parameters and derivatives of the basis with respect to them.

| Name | Kind | Description |
|---|---|---|
| `LsqResult` | class | Result of the direct least-squares fit of one edge. |
| `lsq_fit_function` | function | Direct solution of min_c \|\|f - sum_j c_j omega_j\|\|_2 on [a, b] of ``basis``. Grids supplemented to resolve narrow cells use trapezoidal weights for the fit and RMS error. |
| `lsq_sweep` | function | ``lsq_fit_function`` for every basis of the list, all treated identically. |
| `describe_basis` | function | One-line description: family and shape parameters, number of intervals, interval. |
| `fit_edge` | function | min \|\|W^{1/2}(A c - y)\|\|_2, A = B(t). Returns (c, residual norm). |
| `solve_linear_ode` | function | L u = a_2 u'' + a_1 u' + a_0 u = f by least-squares collocation. |
| `design` | function | Design matrix B^{(deriv)}(t_i)_k, shape (M, n_basis). |
| `evaluate` | function | Values (or derivatives) of the edge sum_j c_j omega_j at the points t. |
| `Reflected` | class | Reflected basis b_k(a+b-t); the derivative of order d gets the factor (-1)^d. |
| `rel_l2` | function | (\|\|u_h-u\|\|_2/\|\|u\|\|_2, False); if \|\|u\|\|_2 < 1e-12 sqrt(M): (RMS, True). |
| `rel_linf` | function | (max\|u_h-u\|/max\|u\|, False); if max\|u\| < 1e-12: (max\|u_h-u\|, True). |
| `deriv_error` | function | Relative L2 error of the derivative of order k (rel_l2 rule). |
| `QIOperator` | class | points(), matrix(), apply(values), stencil(), stencil_width(); templates[j] = (S, R). |
| `make_qi` | function | Quasi-interpolation operator of the given kind on a basis. |
| `qi_fit` | function | Coefficients of the quasi-interpolant of f: c = Lambda f(tau), shape (n_basis,). |
| `KINDS` | constant | quasi-interpolation operators: theta, schoenberg, interp, nodes |
| `refine` | function | Coefficients of the same edge(s) on the nested grid ``new_grid``. |
| `refined_basis` | function | Basis with the same generating space on the nested grid ``new_grid`` (nodes or uniform n). |
| `is_nested` | function | True if ``new`` has the same end points as ``old`` and contains every node of ``old``. |
| `REFINE_TOL` | constant | tolerance of the nesting check of grids and spaces |
| `ShapeRange` | class | Working range (lo, hi) of the dimensionless shape parameter (gamma*h or kappa*h). |
| `BoundedShape` | class | Unbounded theta -> value = lo + (hi - lo) * sigmoid(theta) in (lo, hi). |
| `ReparamTrig` | class | span{1, sin(gamma t), cos(gamma t)} with gamma = value(theta) / h, value = gamma*h in range. `lam()` returns the current gamma (also for `ReparamHyp`: kappa). |
| `ReparamHyp` | class | span{1, sinh(kappa t), cosh(kappa t)} (H_{kappa,kappa}) with bounded kappa*h. |
| `make_reparam` | function | Bounded trainable generating space: family 'T' (lam = gamma) or 'H' (lam = kappa = p = q). |
| `dbasis_dshape` | function | d omega_j^{(deriv)}(t) / ds, shape (..., n_basis), for the trainable shape parameter ``name``. |
| `edge_dshape` | function | d g^{(deriv)}(t) / ds for the edge g = sum_j c_j omega_j; coeffs (n_basis,). |
| `ShapeTrajectory` | class | Trajectory of the shape parameter during training. |

## `minimal_kan.baselines`

Competing edge bases with the interface of `MinimalSplineBasis` (`n_basis`, `eval(t, deriv)`), edge-wise layers and networks on them, the MLP baseline and wrappers of the external libraries (pykan, efficient-kan; extra `bench`). The factory functions fix the options of the configurations used in the experiments.

| Name | Kind | Description |
|---|---|---|
| `EdgeBasis` | class | Base class of the competing edge bases (see module docstring). |
| `INPUT_MAPS` | constant | input maps of the competing bases |
| `ChebyshevBasis` | class | T_0..T_deg of the mapped input s; n_basis = deg + 1. |
| `FourierBasis` | class | Harmonics cos(k w s), sin(k w s), k = 1..K, of the mapped input s; optional constant column. |
| `SineBasis` | class | sin(k pi (s + 1)/2), k = 1..n_basis (SineKAN type); values only. |
| `GaussianRBFBasis` | class | m Gaussians exp(-((t - c_i)/w)^2), centres uniform on [a, b] (FastKAN type). |
| `BSplineBasis` | class | Uniform B-splines of order k on [a, b] with G intervals; n_basis = G + k (see module doc). |
| `bspline_sparse` | function | (vals, dvals, idx), each (..., k+1); dvals = d/dx (None when need_d is False). |
| `SparseBSplineLayer` | class | Edge layer y_q = sum_p sum_i c[q, p, i] N_k(...) on the sparse B-spline basis (no base branch). |
| `EdgeKANLayer` | class | Edge-wise layer on a shared basis or on one basis per input (see module docstring). |
| `EdgeKAN` | class | Stack of edge-wise layers. |
| `ModelInfo` | class | Description object of a model (``family`` and free fields; ``describe()`` for logs). |
| `MLP` | class | Fully connected net widths = [n_in, w_1, ..., w_D, n_out] with bias, float64 by default. |
| `ACTIVATIONS` | constant | activations of the MLP |
| `mlp_param_count` | function | Number of parameters of an MLP with ``depth`` hidden layers of ``width`` (with bias). |
| `mlp_width_for_budget` | function | (width, n_params) with the parameter count closest to ``budget``; ties -> smaller width. |
| `PykanNet` | class | KAN of the pykan library with a given grid (extra bench). |
| `EffKANNet` | class | KAN of the efficient-kan library (extra bench). |
| `STRUCTURED_KINDS` | constant | kinds of the structured bases |
| `structured_basis` | function | Chebyshev / Fourier / sine basis on the mapped input s = 2(t-a)/(b-a) - 1, clamped, n_basis functions. |
| `structured_kan_layer` | function | Edge-wise layer on a structured basis, coefficients ~ N(0, (sigma_c / sqrt(n_basis))^2), optional SiLU base. |
| `structured_kan` | function | Network of structured-basis layers. |
| `equalize_budget` | function | Number of functions per edge of a structured basis with the budget of a minimal spline (n + 2). |
| `bspline_kan_layer` | function | B-spline KAN layer (Cox-de Boor, input clamped to [a, b], coefficients ~ N(0, sigma_c^2), optional SiLU base). |
| `bspline_kan` | function | B-spline KAN network. |
| `rbf_layer` | function | Gaussian-RBF layer (FastKAN type), optional LayerNorm of the RBF input and base branch. |
| `cheb_layer` | function | Chebyshev layer (ChebyKAN type): s = tanh(x)/a or x/a, recurrence. |
| `cheb_vec_layer` | function | Chebyshev layer with T_k(s) = cos(k arccos s), s clamped to [-1, 1] (vectorised evaluation). |
| `fourier_layer` | function | Fourier layer (FourierKAN type): cos/sin(k w0 x), k = 1..G, bias. |
| `basis_kan_layer` | function | Edge-wise layer on one basis shared by all inputs or on one basis per input. |
| `kan2_chebyshev` | function | Chebyshev basis on s = (2t - a - b)/(b - a), no clamping. |
| `kan2_fourier` | function | Fourier basis (1, cos(k pi s), sin(k pi s)), n_basis = 2K + 1. |
| `kan2_rbf` | function | Gaussian RBF basis with centres uniform on [a, b]. |
| `kan2_cubic_bspline` | function | Cubic B-spline basis: n intervals, n + 3 functions, cardinal form. |
| `local_fused` | function | Edge layer contraction for a locally supported basis with a sparse backward pass: ``local_fused(x, coef, evaluator)``, coef (n_out, n_in, K), evaluator(x, need_d) -> (vals, dvals, idx). |
