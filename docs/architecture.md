# Architecture

The only distribution is the library `minimal-kan`. The bench runner and experiments live in the checkout.

```
src/minimal_kan/                library (pip install -e .)
  basis/                        generating spaces, grids, MinimalSplineBasis, checks, mpmath reference
  fit/                          least squares, quasi-interpolation, exact refinement, trainable shape
  nn/                           EdgeSpec, KANLayer, KAN, KANLinear, initialisation
  baselines/                    competing edge bases and layers, MLP, pykan / efficient-kan wrappers
bench/mkbench.py                experiment CLI (python bench/mkbench.py)
bench/src/minimal_kan_bench/     experiment runner internals
  config, registry, runner, training, stats, compare, analysis, tables, provenance, cli
  tasks/                        task interface and the generic task types (regression, lsq-sweep)
  common/                       numerical blocks shared by several suites
  suites/<family>/              task types, methods, targets and analyses of one experiment family
experiments/<name>/             one experiment: PROTOCOL.md, config.yaml, analysis.yaml, results/
bench/tests/                   bench and experiment regression tests
tests/                          library/, math/, and repository-wide tests
```

## Dependency direction

Imports go one way only:

```
minimal_kan.basis  <-  minimal_kan.fit  <-  minimal_kan.nn        minimal_kan.baselines
                 ^ (library)
minimal_kan_bench core: config, registry, runner, training, stats, ...
                 ^
minimal_kan_bench.common
                 ^
minimal_kan_bench.suites.<family>
                 ^
experiments/<name>/   (declarative: YAML only)
```

* The library never imports the bench. Inside the library `basis` imports nothing else, `fit` imports
  `basis`, `nn` imports `basis` and `fit`; `baselines` is self-contained.
* A suite imports `minimal_kan`, the bench core and `minimal_kan_bench.common`, never another suite and never
  `experiments/`. Code needed by two suites moves to `common`.
* An experiment contains no code that the bench imports: it declares the task, methods, targets, seeds and
  analysis by registered names. Suites whose design is a fixed stored layout (`ode`, `shape-recovery`, the
  former protocols with per-part seed sets) build that layout in code and restrict it to the methods, targets
  and `seeds.init` of the config (`common.layout`); a config item the layout does not run is a `ConfigError`. Its stored data are under its own `results/raw/`; a file used by several
  experiments is stored once and referenced as `../<owner>/results/raw/...`.

## Registries and suites

Everything an experiment config names is registered in `minimal_kan_bench.registry` (kinds `task`,
`method`, `target`, `metric`) or as an analysis kind (`analysis.register_analysis`). The generic task types
live in `tasks/`; the suites are imported by `registry._load_builtins` and add the task types of their
experiment family (`ode`, `forecasting`, `timing`, `continual`, ...). `python bench/mkbench.py list` prints everything
registered.

## One copy of each component

* One implementation of the minimal-spline basis (`minimal_kan.basis`), one KAN layer (`minimal_kan.nn`),
  one implementation of each competing basis (`minimal_kan.baselines`); variants are options, not copies.
* One training loop (`minimal_kan_bench.training`), one statistics module (`stats`), one runner with
  resumption and provenance (`runner`, `provenance`).

## Guard tests

The rules above are checked by tests, so a violation fails CI:

| Test | Checks |
|---|---|
| `bench/tests/test_suite_imports.py` | no suite imports another suite; `common` imports no suite |
| `bench/tests/test_no_former_paths.py` | configs and experiment tests reference only `results/` of existing experiments |
| `tests/test_no_removed_code.py`, `tests/library/test_no_former_imports.py` | no imports of removed modules, no paths into removed trees |
| `bench/tests/test_review_v2_suites_internals.py` | `minimal_kan_bench` uses only the public API of `minimal_kan` (no `._private` names) |

## What `python bench/mkbench.py verify --all` does and does not check

`verify --all` re-runs the *analysis* of every experiment on its stored `results/raw` and compares numbers and
verdicts with the stored `results/analysis.json`. It does not execute the computational code of the suites
(training, collocation, least squares) and does not re-create raw data: a change in `minimal_kan` or in the
`run_step` code of a suite leaves `verify --all` at 29/29. Those code paths are checked only by the
re-training / resample tests and the golden fixtures, which are marked `reference_platform` and run only on the
reference machine (macOS arm64, torch 2.13), not in CI. CI runs the platform-independent tests (properties of
bases and layers, statistics, configs, guards) and `verify --all`. See
[experiments.md](experiments.md#what-the-tests-check).

## Numerical conventions

All computations are in `float64`. Experiment jobs set `torch.set_default_dtype(torch.float64)` for their
process; the tests restore the default dtype after each test (`bench/tests/conftest.py`). Every job is a
pure function of (config, cell, seed), so results do not depend on the number of workers.
