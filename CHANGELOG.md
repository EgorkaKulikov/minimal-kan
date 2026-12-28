# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

- Added arbitrary positive polynomial orders, higher-order generating vectors,
  mixed-order KAN edges, local quasi-interpolation and nested refinement (#68).
  The default order remains two.

## [3.0.0] - 2026-12-14

### Breaking changes and migration

- The benchmark runner is no longer a separate installable distribution. Instead of installing
  `minimal-kan-bench` or invoking the installed `mkbench` command, install `.[bench]` from the
  repository root and run `python bench/mkbench.py` from the checkout. Add the `baselines` extra
  for experiments that use the optional external KAN implementations.
- `KANLayer.edge_function`, `KANLayer.edge_functions`, and `KAN.layer_edge_functions` no longer
  include a custom residual module in the edge decomposition. Pass `include_base=False` to inspect
  the spline edges. The custom module still participates in the forward pass; plain `nn.SiLU`
  can still be included in edge inspection.

### Library and checkpoint compatibility

- Support clamped residual branches with different domains per edge. Transfer fitted coefficients
  using `KANLayer.set_edge_coefficients` with the destination edge's basis.
- Construct the receiving model with the matching grid and topology before loading a checkpoint.
  New checkpoints record edge routing, parametrization, and sharing; legacy checkpoints are checked
  against the information they contain. Use `assign=False` when a `KAN` shares residual parameters
  or persistent buffers. Recreate the optimizer after `KANLinear.refine` replaces spline parameters.
- Improve numerical robustness in least-squares fitting, spline and baseline differentiation,
  quasi-interpolation, and nested-grid refinement.

### Benchmarks and reproduction

- Use a shared experiment plan for running, resampling, and analyzing records. Resume matches the
  configuration and execution inputs, and analysis keeps selected live rows separate from archived
  rows for the same cells. New journal rows link to unique provenance files. Timing runs require
  `--workers 1`; thread settings within measurement blocks are unchanged by this restriction.
- Add the [Mini-KAN paper reproduction guide](docs/reproduction/README.md) and distinguish exporting
  archived results from rerunning experiments. Expand regression checks for the library and runner.

### Known limitations

- The E14 summary for a run with only time-to-tolerance measurements (M2) can say that Chebyshev is
  faster even when the reported ratio of the other method's time to Chebyshev's time is below one.
- When E14 has per-epoch measurements (M1) but no M2 rows, its summary can report that no comparable
  pair reached a common tolerance rather than stating that M2 was not measured.

## [2.1.0] - 2026-11-12

Fixes from the review of 2.0.0. Stored experiment results are unchanged (`mkbench verify --all`: 29/29);
the three experiments whose published protocol selects the best state on the test set keep it through an
explicit `legacy_stop_on_test: true`.

### Library (`minimal_kan`)
- Correct gradient in the shape parameter: nodal parametrisation (the quasi-interpolation matrix is built
  in the graph when the shape is trainable), trainable `Hyp(p, q)` in both `p` and `q`, `Trig` at small `γ`.
- Admissibility checks: `LocalHyp`/`LocalTrig` no longer reject admissible `κh`; resonance is checked on every
  pair of neighbouring steps of a non-uniform grid; `ExpTrig`/`DampedTrig` have their own step check.
- `ExpRates`/`DampedTrig` are accurate at small `λh` (series); trainable `Hyp(p≠q)`, `ExpPair`, `ExpTrig` warn
  at `λh < 1e-4` and point to the local frames.
- At the ends of the interval autograd agrees with `derivative()`; `derivative(..., outside="zero")`.
- Basis evaluation is stateless under `vmap`/`jacrev`/`torch.compile`; `KANLinear` works in float32 models
  and its `refine` uses `fit.refine`.
- Public accessors used by the experiment base: `KANLayer.edge_slot`, `edge_slots`, `edge_basis`,
  `group_basis`, `group_tau`, `ReparamTrig/ReparamHyp.lam()`, `MinimalSplineBasis.is_static`,
  `baselines.local_fused`.
- `fit.lsq` records why the condition number could not be computed (`LsqResult.cond_error`).
- Removed: `KANLayer.describe_edges`.

### Experiment base (`minimal_kan_bench`)
- Records: a truncated last JSONL line is skipped and repaired before appending; the resume key includes a
  hash of the job parameters (old records still match by `cell#seed`).
- Configuration: numeric fields are coerced (`1e-3` in YAML), missing fields give `ConfigError` with the
  field name; the job composition and seeds of the experiments are listed in `config.yaml`.
- `verify`: compares timings within a factor (`--timing-ratio`, `--no-check-timing`); `verify --all` fails on
  an empty or missing root and on an experiment with a broken configuration.
- Verdicts: an exact fit decides the cell; an unknown rival is an error.
- Training: the last epoch is always checked; best-state selection uses the validation set unless
  `legacy_stop_on_test: true`; several `seeds.batch` give separate jobs.
- One implementation of the statistics, the `m·10^e` formatter (`tables.sci`), JSONL reading and the
  factories of generating spaces (`common.families`); data paths are resolved from the experiment directory.
- `efficient-kan`/`pykan` from the registry work in the generic regression task.
- `tools/data_manifest.py --check` fails on missing files (`--strict` also on unlisted ones).

### Tests and CI
- CI runs one small cell of every suite, the verdict statistics and property tests of the competing bases;
  the golden-fixture marker is set only by the golden loader; guards catch indirect imports and paths.
- Weekly job with the slow tests; `filterwarnings`; ruff also checks F401/F841.

### Packaging
- SPDX licence and `bench/LICENSE`; scipy and matplotlib are dependencies of the experiment base, which
  requires `minimal-kan>=2.0,<3`; no tests in the sdist; project URLs and classifiers.

## [2.0.0] - 2026-11-12

New architecture: the library `minimal_kan` (`basis`, `nn`, `fit`, `baselines`, one implementation of every
component), the experiment base `minimal_kan_bench` (`mkbench run|analyse|verify|resample`, suites over the
shared code in `minimal_kan_bench.common`) and 29 experiments, one directory each in `experiments/<name>/`;
CI runs `mkbench verify --all`. Breaking changes of the API are listed under "Removed". Earlier states are
available at the tags `pre-arch-2026-11` (before this release), `pre-cleanup-2026-11` (last state with the
removed code) and `archive-2026-11` (`archive/`).

### Library (`minimal_kan`)
- Public API = four subpackages: `basis`, `nn`, `fit`, `baselines` (each with `__all__`, docs/api.md).
- `basis`: one hierarchy of generating spaces (Poly, Trig/LocalTrig, Hyp/LocalHyp, ExpPair/ExpRates, TExp,
  ExpTrig/DampedTrig, Custom), arbitrary grids, admissibility checks on construction, mpmath reference.
- `nn`: one `KANLayer` / `KAN` with heterogeneous edges (`EdgeSpec`), coefficient or nodal parametrisation,
  `KANLinear` with the efficient-kan signature and exact `refine`.
- `fit`: direct least squares, collocation of linear ODEs, quasi-interpolation, exact refinement to nested
  grids (`refine`), bounded trainable shape parameters and their basis derivatives.
- `baselines`: one implementation per competing family (B-spline, Chebyshev, Fourier, sine, Gaussian RBF,
  MLP, pykan / efficient-kan wrappers); the variants used in the experiments are explicit options and
  factory functions.
- Differences between the variants of a competitor that change the compared model (input map and clamping
  of Chebyshev / Fourier, Fourier column order and constant, RBF centres and LayerNorm, base branch,
  initialisation) are options of `baselines`; parameter names changed: RBF `layernorm.*` -> `input_norm.*`,
  residual weight of the layer `w` -> `w_base`; clamp counters are no longer stored in the state dict.

### Removed
- Subpackages `minimal_kan.core`, `minimal_kan.kan2` and `minimal_kan.bench` (including `grant_bench`): their
  functionality is in `basis`, `nn`, `fit`, `baselines` and in the experiment base. Main correspondences:
  `core.BasisConfig` + `core.MinimalSplineBasis` -> `basis.MinimalSplineBasis(nodes, generating)`;
  `core.MinimalSplineKANLayer`, `kan2.KANLayer2` -> `nn.KANLayer`; `core.MinimalSplineKAN`, `kan2.KAN2` ->
  `nn.KAN`; `core.lsq_fit_edge` -> `fit.lsq_fit_function`; `kan2.qi` -> `fit.qi`; `core.shape_estimation`,
  `core.shape_derivative` -> `fit.shape`; `core.competing_bases`, `kan2.competitors`,
  `bench.baseline_kan`, `grant_bench.edges_own` -> `baselines`.
- `experiments/paper-ml/`, `experiments/kan2/`, `tools/reproduce_paper.py` (replaced by `mkbench verify`),
  `archive/`, the tests of the removed code, the migration and implementation notes of the removed code.

### Experiment base (`minimal_kan_bench`, `bench/`)
- Separate package with the command `mkbench` (`list`, `run`, `analyse`, `verify`, `resample`): declarative
  YAML configs, registries of tasks / methods / targets / metrics / analyses, one training loop, a runner
  with resumption and provenance, statistics, tables. Suites add the task types of experiment families;
  shared numerical code is in `minimal_kan_bench.common`.
- All 29 experiments are directories `experiments/<name>/` (index: `experiments/INDEX.md`) with their stored
  records in `results/raw/`; former identifiers are aliases. `MIGRATION.md` of each experiment records how
  the stored results were checked against the implementation that produced them.

### Tests and CI
- `tests/library`, `tests/bench_pkg`, `tests/math`; guard tests for the dependency rules. Comparisons with
  stored runs and golden fixtures are marked `reference_platform` and run on the reference platform only.
- CI: ruff, tests without `slow` / `reference_platform`, `mkbench verify --all`.

### Removed from the repository (review of 2026-11-10)
- Run logs and the author's working protocols from the repository (protocols are not published;
  experiment `PROTOCOL.md` files quote the decisive wording). Both remain in the history up to the tag
  `pre-arch-2026-11`.

### Packaging and release
- Runtime dependencies reduced to what the library imports (torch, numpy, scipy, mpmath) with lower
  bounds; the paper bench, the experiment scripts and development tools moved to the extras `bench`,
  `paper` and `dev`. The exact environment of the published runs is `requirements-paper.lock.txt`.
- The extra `tslib` no longer conflicts with the base dependencies.
- `requires-python` set to `>=3.12` (the reference numpy/scipy need it).
- Added `authors`, `minimal_kan.__version__`, `py.typed`, `CITATION.cff`, this changelog, a GitHub
  Actions workflow, a ruff configuration and a pre-commit hook.

## [1.0.0] - 2026-10-24

State after the repository restructure (commit 161e52f): installable package `minimal_kan` with the
subpackages `core`, `kan2` and `bench`; experiments under `experiments/`, closed explorations under
`archive/`; tests under `tests/{core,bench,kan2,experiments}`.
