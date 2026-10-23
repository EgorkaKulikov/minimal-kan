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
  `diagnostics()`, `clip_fraction()`.
* `make_generating(cfg)` and the generating functions `PolynomialGenerating`,
  `TrigonometricGenerating`, `HyperbolicGenerating`; `ExponentialGenerating`, `DampedTrigGenerating`
  (`minimal_kan.core.generating_exp`); well-conditioned frames for small λh:
  `LocalTrigGenerating`, `LocalHypGenerating`, `make_generating_stable(cfg)`
  (`minimal_kan.core.generating_local`).
* `minimal_kan.core.gate`: `run_gate(cfg)` rejects degenerate configurations (e.g. γh near a
  multiple of π) and returns a `GateReport`; `GateRejected`, `GateThresholds`, `gate_summary`.

### Derivative with respect to the shape parameter — `minimal_kan.core.shape_derivative`

* `dbasis_dshape(basis, t, name, deriv=0)` — dense ∂_s ω_j^{(deriv)}(t) for the parameter `name`
  (`"gamma"`, `"p"`, ...); `dbasis_dshape_sparse(...)` — the three nonzero values and indices;
  `edge_dshape(basis, coeffs, t, name, deriv=0)` — ∂_s of an edge g = Σ c_j ω_j, O(1) per point.

### Layers and networks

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
  (`targets10`, `targets12`), edge implementations (`edges12`, `edges12_stable`, `edges_ext`,
  `edges_own`), sparse B-spline layer (`sparse_bspline`), sweeps and statistics (`sweep12`,
  `lattice12`, `stats`, `region12`, ...). They are called by the scripts in
  `experiments/paper-ml/`; see [reproduce-paper-ml.md](reproduce-paper-ml.md).

## `minimal_kan.kan2` — special minimal splines

Arbitrary generating functions, non-uniform grids and quasi-interpolation: see [kan2.md](kan2.md).
