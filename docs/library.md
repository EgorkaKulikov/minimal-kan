# Library guide

All names below are importable after `pip install -e .`; signatures are abbreviated. Docstrings in
the code are partly in Russian; [`implementation-notes.md`](implementation-notes.md) describes the
design and the known limitations (in Russian).

## `minimal_kan.core` — minimal-spline edges

### Basis — `minimal_kan.core.minimal_spline_basis`

* `BasisConfig(family, n, a=-1.0, b=1.0, gamma=None, p=None, q=None, l1=None, l2=None, mu=None,
  shift=True, dtype=torch.float64, eval_mode="auto", ...)` — configuration of the basis on a uniform
  grid of `n` intervals of `[a, b]`; the basis has `n + 2` functions. Families:
  * `"B"` — (1, t, t²): quadratic B-splines;
  * `"T"` — (1, sin γt, cos γt), parameter `gamma`;
  * `"H"` — (1, sh pt, ch qt), parameters `p`, `q` (q ≥ p > 0);
  * `"EP"` — span{1, e^{l1 t}, e^{l2 t}}, parameters `l1`, `l2`;
  * `"ET"` — (1, e^{−μt} cos γt, e^{−μt} sin γt), parameters `mu`, `gamma`.
* `MinimalSplineBasis(cfg)` — `basis(t, deriv=0)`: dense matrix of ω_j^{(deriv)}(t), shape
  `(..., n+2)`; `basis_sparse(t, deriv=0)`: the three nonzero values per point and their indices;
  `diagnostics()`, `clip_fraction()`. Inputs outside `[a, b]` are clipped to the boundary (zero
  gradient there); if more than 1% of the inputs of a call are clipped, a `RuntimeWarning` is issued
  once per basis (`reset_clip_stats()` re-arms it), and `clip_fraction()` reports the running fraction.
* `make_generating(cfg, stable=True)` and the generating functions `PolynomialGenerating`,
  `TrigonometricGenerating`, `HyperbolicGenerating`; `ExponentialGenerating`, `DampedTrigGenerating`
  (`minimal_kan.core.generating_exp`). By default (`stable=True`) T_γ and H_{κ,κ} with `shift=True`
  use the well-conditioned frames `LocalTrigGenerating`, `LocalHypGenerating`
  (`minimal_kan.core.generating_local`): same space, same basis, rounding-level accuracy down to
  λh = 1e-6. `stable=False` gives the classical frames (1, sin, cos) / (1, sinh, cosh), whose basis
  error grows like ε/(λh)² (3e-4 at λh = 1e-6); use it only to reproduce results computed with them.
  A trainable H (`trainable_shape=True`) keeps the classical frame with two parameters p, q; for a
  single trainable κ in the stable frame use `make_generating_stable(cfg)`.
* Admissible shape parameters in `core`:
  * T_γ: the basis degenerates at γh = 2πm (m ≥ 1); evaluation then raises `FloatingPointError`
    and `run_gate` rejects. At γh = πm with odd m the limit is regular, but the chain coefficient is
    0/0 in floating point and the computed spline is arbitrary while still a partition of unity;
    `run_gate` rejects it by the criterion Q7 (chain denominator at rounding level), while
    |γh − πm| > 1e-9 passes. The working range of `shape_estimation.ShapeRange` is γh ∈ [1e-2, 3].
  * H_{κ,κ}: `run_gate` rejects from κh ≈ 5 and `MinimalSplineBasis` raises `ValueError` above
    κh = 6 (the basis error is ~1e-9 at κh = 6 and grows to ~1e-4 at 10). This is a limit of the
    `core` implementation, not of the basis: use `minimal_kan.kan2`, which stays accurate up to
    κh ≈ 100, or refine the grid.
* `minimal_kan.core.gate`: `run_gate(cfg)` rejects configurations that violate the direct invariants
  (partition of unity, support, reproduction, C¹) or cannot be built (see above) and returns a
  `GateReport`; `GateRejected`, `GateThresholds`, `gate_summary`.

### Derivative with respect to the shape parameter — `minimal_kan.core.shape_derivative`

* `dbasis_dshape(basis, t, name, deriv=0)` — dense ∂_s ω_j^{(deriv)}(t) for the parameter `name`
  (`"gamma"`, `"p"`, ...); `dbasis_dshape_sparse(...)` — the three nonzero values and indices;
  `edge_dshape(basis, coeffs, t, name, deriv=0)` — ∂_s of an edge g = Σ c_j ω_j, O(1) per point.

### Layers and networks

* `minimal_kan.core.KANLinear` — drop-in replacement for `efficient_kan.KANLinear` (quadratic only), with
  `regularization_loss()` and exact grid refinement `refine(new_grid_size)` for nested uniform grids;
  see [api.md](api.md) and [math.md](math.md). `update_grid` is intentionally not provided.

* `MinimalSplineKANLayer(n_in, n_out, cfg, use_base=False, ...)` (`minimal_kan.core.kan_layer`) —
  KAN layer; `cfg` is one `BasisConfig` or a list with one configuration per input coordinate.
  Methods: `forward`, `edge_functions`, `n_trainable`, `describe_edges`.
* `MinimalSplineKAN(widths, cfg, use_base=False, share_basis=True, ...)`
  (`minimal_kan.core.kan_model`) — network Φ_{L−1} ∘ … ∘ Φ_0 with layer widths `widths`.
* `InitConfig`, `reference_functions`, `project_to_basis` (`minimal_kan.core.init_schemes`) —
  initialization in coefficient space or in function space, identical for all compared bases.

### Fitting

* `lsq_fit_edge(cfg, f)` (`minimal_kan.core.lsq_fit`) — direct least squares for one edge; returns
  `LsqResult` (`rmse`, `linf`, `cond`, `coef`, ...); `lsq_sweep(cfgs, f)` over several configurations.
* `TrainConfig`, `train_model(model, data, cfg)`, `make_dataset(target, cfg)`, `set_determinism(seed)`,
  `count_parameters(model)`, `compare_families(...)` (`minimal_kan.core.training`) — the common
  training harness (same conditions for every compared basis).
* `minimal_kan.core.shape_estimation` — selection of the shape parameter from data:
  `two_stage_estimate(family, n, fit_fn, ...)` (scan, then refinement), `TrainableShapeKAN(widths,
  cfg, rng=None, ...)` with a bounded trainable γ or κ (`ShapeRange`, `BoundedShape`), and
  `verify_gradient_path`.

### Targets and competing bases

* `minimal_kan.core.targets`: `TargetFunction`, `get_target(name)`, `list_targets(structure=None,
  d=None)`, `targets_by_structure()` — controlled targets (1D, additive, separable, compositional).
* `minimal_kan.core.competing_bases`: global edge bases `FourierEdgeBasis`, `SineEdgeBasis`,
  `ChebyshevEdgeBasis`, networks `StructuredKANLayer`, `StructuredKAN(widths, kind, n_basis, ...)`,
  and `equalize_budget(n, kind)`.

## `minimal_kan.bench` — benches of the ML paper

* `minimal_kan.bench.baseline_kan`: `BSplineBasis`, `BSplineKANLayer`, `BSplineKAN` — cubic B-spline
  KAN used as the external reference.
* `minimal_kan.bench.calendar_kan`: `CalendarKAN` — one-layer minimal-spline KAN with calendar edges
  for long-term forecasting (used inside the Time-Series-Library, see
  [installation.md](installation.md)).
* `minimal_kan.bench.grant_bench`: drivers of the experiments of the ML paper — target sets
  (`targets10`, `targets12`), edge implementations (`edges12`, `edges12_stable` — kept for compatibility,
  the stable frames are now the default of `edges12`; `edges_ext`,
  `edges_own`), sparse B-spline layer (`sparse_bspline`), sweeps and statistics (`sweep12`,
  `lattice12`, `stats`, `region12`, ...). They are called by the scripts in
  `experiments/paper-ml/`; see [reproduce-paper-ml.md](reproduce-paper-ml.md).

## `minimal_kan.kan2` — special minimal splines

Arbitrary generating functions, non-uniform grids and quasi-interpolation: see [kan2.md](kan2.md).
