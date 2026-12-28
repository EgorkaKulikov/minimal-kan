# minimal-kan

Kolmogorov–Arnold networks (KAN) whose edge functions are **quadratic minimal splines**. An edge is a
linear combination of a minimal-spline basis built from a generating vector function (1, ρ, σ): the
generating space of the edge (polynomial, trigonometric, hyperbolic, exponential, damped oscillatory or
user-defined) is chosen for the data, while the basis keeps local support (three nonzero functions at any
point) on uniform or non-uniform grids. Values and derivatives with respect to the input and to the shape
parameter cost the same per input point for any number of grid intervals. Everything is computed in
`float64` with PyTorch.

## Installation

Python 3.12 (tested with 3.12.4). CPU is the reference platform.
See [PyTorch compatibility](docs/api.md#pytorch-compatibility) for precision, compilation and CUDA tests.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,bench]"    # library, test tools and experiment runner dependencies
. .venv/bin/activate
```

`pip install -e .` alone installs the library with its runtime dependencies (torch, numpy, mpmath).
The experiment runner is not installed; run it from the checkout with `python bench/mkbench.py`.
Install `.[bench,baselines]` to run comparisons with pykan or efficient-kan.
Extras, the exact environment of the stored runs and the third-party code of the forecasting
experiment: [docs/installation.md](docs/installation.md).

## Quick start

Run [`examples/quickstart.py`](examples/quickstart.py) from the repository root:

```bash
.venv/bin/python examples/quickstart.py
```

The script evaluates a trigonometric spline basis, runs a KAN layer with different generating spaces
on its two inputs, and reports an output shape of `(4, 3)`. It then fits the same target with 12
coefficients in each basis: the trigonometric fit is exact up to rounding (`linf` about `3.6e-15`),
while the quadratic B-spline fit gives `linf` about `5.5e-03`.

[`examples/shishkin_nodal_kan.py`](examples/shishkin_nodal_kan.py) shows a non-uniform Shishkin grid
with the generator (1, t, e^{-λt}), quasi-interpolation, and a multilayer KAN with edges represented
by nodal values. Run it with `.venv/bin/python examples/shishkin_nodal_kan.py`.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/minimal_kan/`](src/minimal_kan) | Library: spline bases and grids (`basis`), KAN layers (`nn`), fitting and refinement (`fit`), and comparison models (`baselines`) |
| [`bench/`](bench) | Checkout experiment runner (`bench/mkbench.py`) and its tests |
| [`experiments/`](experiments) | Protocols, configurations, and stored results; see the [experiment index](experiments/INDEX.md) |
| [`tests/`](tests) | Library, benchmark, and mathematical checks |
| [`tools/`](tools) | Reproduction, data verification, and setup scripts |

See the [architecture guide](docs/architecture.md) for package boundaries and dependencies.

## Experiments

```bash
python bench/mkbench.py list                                   # task types, methods, targets, metrics, experiments
python bench/mkbench.py verify experiments/lsq-accuracy-ceiling   # re-run the analysis on the stored data, compare
python bench/mkbench.py verify --all                           # the same for every experiment (numbers and verdicts)
python bench/mkbench.py run <name> --workers 4                 # run (or resume) an experiment
python bench/mkbench.py resample <name> --cells 4 --seeds 1    # re-train a sample of stored jobs, compare
```

Experiments are addressed by directory, name or alias (`python bench/mkbench.py verify E0`). The results are
`experiments/<name>/results/analysis.json` and `results/tables/`; the repository makes no claims beyond
them. How an experiment is built: [docs/experiments.md](docs/experiments.md); how to reproduce the stored
results: [docs/reproduce.md](docs/reproduce.md).

## Tests

```bash
.venv/bin/python -m pytest -q -m "not slow and not reference_platform"   # as in CI
.venv/bin/python -m pytest -q                                            # full suite (reference platform)
```

Tests marked `reference_platform` compare with stored runs bit for bit and hold only on the platform that
produced them; see [docs/reproduce.md](docs/reproduce.md).

## Documentation

* [docs/architecture.md](docs/architecture.md) — layers, dependency rules, guard tests.
* [docs/api.md](docs/api.md) — public API of `minimal_kan`.
* [docs/math.md](docs/math.md) — generating spaces, support, admissible shape parameters, grid refinement.
* [docs/experiments.md](docs/experiments.md) — structure of an experiment, writing a new one, test markers.
* [docs/reproduce.md](docs/reproduce.md) — verification, reference environment, data manifest.
* [docs/installation.md](docs/installation.md) — extras, lock file, forecasting dependencies.
* [CHANGELOG.md](CHANGELOG.md) — changes between versions.

## Manuscript and citation

To reproduce the results of the Mini-KAN paper, follow the [reproduction guide](docs/reproduction/README.md).
To cite the software, use [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE). Institutional context is recorded in [NOTICE.md](NOTICE.md). Third-party code fetched by `tools/setup_tslib.sh` (Time-Series-Library, TimeKAN) and the patches applied to it remain under the licenses of those projects.
