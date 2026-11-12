# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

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
