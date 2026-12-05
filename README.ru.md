# minimal-kan

English version: [README.md](README.md)

Kolmogorov–Arnold networks (KANs) with **quadratic minimal-spline edge functions**.
An edge is a linear combination of a minimal-spline basis constructed from the generating vector function
(1, ρ, σ). Its generating space (polynomial, trigonometric, hyperbolic,
exponential, damped oscillatory, or user-defined) is chosen to match the data, while the basis
retains local support (three functions are nonzero at each point) on uniform and nonuniform
grids. Evaluating an edge and its derivatives with respect to the input and shape parameter has the same
pointwise cost for any number of grid intervals. All computations use PyTorch `float64`.

## Installation

Python 3.12 (tested with 3.12.4), CPU only.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,bench]"    # library + pytest, ruff, and external baselines
.venv/bin/pip install -e bench             # experiment base (minimal_kan_bench package, mkbench command)
```

A single `pip install -e .` installs only the library and its dependencies (torch, numpy, mpmath); scipy
and matplotlib are installed with the experiment base. Neither package is published on PyPI: the experiment
base requires `minimal-kan>=2.0,<3`, so both packages are installed from the same clone, as above (a wheel
of `bench/` alone will not find the library). Additional dependency groups, the exact environment of the stored runs, and third-party
forecasting code are described in [docs/installation.md](docs/installation.md).

## Examples

[`examples/quickstart.py`](examples/quickstart.py) constructs a basis with generating function (1, sin 4t, cos 4t), a
KAN layer with different generating functions on its two inputs, and a direct least-squares fit. The target lies in
the span of the `T` generating function, so the fit is exact up to rounding (`linf=3.6e-15`), whereas quadratic
B-splines with the same 12 coefficients give `linf=5.5e-03`.
[`examples/quickstart_layers.py`](examples/quickstart_layers.py) demonstrates a nonuniform Shishkin grid with generating function
(1, t, e^{-λt}), quasi-interpolation, and a KAN whose edges are stored as nodal values.

## Repository layout

| Path | Contents |
|---|---|
| `src/minimal_kan/basis/` | generating spaces, grids, `MinimalSplineBasis`, admissibility checks, mpmath reference |
| `src/minimal_kan/nn/` | `EdgeSpec`, `KANLayer`, `KAN`, `KANLinear` (efficient-kan signature), initialization |
| `src/minimal_kan/fit/` | direct least squares, quasi-interpolation, exact grid refinement, trainable shape parameter |
| `src/minimal_kan/baselines/` | alternative bases and layers (B-splines, Chebyshev, Fourier, RBF), MLP, pykan / efficient-kan wrappers |
| `bench/` | `minimal_kan_bench` experiment base: configurations, registries, a shared training loop, execution, statistics, tables, `mkbench`; `common/` contains shared numerical components; `suites/` contains job types for experiment families |
| `experiments/<name>/` | one directory per experiment: protocol, configuration, analysis specification, stored results ([index](experiments/INDEX.md)) |
| `tests/` | `library/` (library), `bench_pkg/` (experiment base and all experiments), `math/` (symbolic and high-precision theory checks) |
| `tools/` | `setup_tslib.sh` (third-party forecasting code), `data_manifest.py` (stored-data SHA256), provenance stamps |

## Experiments

```bash
mkbench list                                      # job types, methods, targets, metrics, experiments
mkbench verify experiments/lsq-accuracy-ceiling   # repeat analysis on stored data and compare
mkbench verify --all                              # same for all experiments (numbers and verdicts)
mkbench run <name> --workers 4                    # run or resume an experiment
mkbench resample <name> --cells 4 --seeds 1       # retrain sampled stored jobs and compare
```

Results are in `experiments/<name>/results/analysis.json` and `results/tables/`; the repository makes
no claims beyond these records. Experiment structure is described in [docs/experiments.md](docs/experiments.md),
and reproduction in [docs/reproduce.md](docs/reproduce.md).

## Tests

```bash
.venv/bin/python -m pytest -q -m "not slow and not reference_platform"   # as in CI
.venv/bin/python -m pytest -q                                            # full suite (reference platform)
```

## Documentation

[docs/architecture.md](docs/architecture.md), [docs/api.md](docs/api.md), [docs/math.md](docs/math.md),
[docs/experiments.md](docs/experiments.md), [docs/reproduce.md](docs/reproduce.md),
[docs/installation.md](docs/installation.md), [CHANGELOG.md](CHANGELOG.md).

## Papers

* E. K. Kulikov, A. A. Makarov, K. A. Shishin. *Kolmogorov–Arnold networks with minimal-spline edges: matching the
  edge space to the target* — manuscript in preparation for submission.
* The basis properties used by the code are proved in companion works by the same authors.

## License

MIT; see [LICENSE](LICENSE). Third-party code downloaded by `tools/setup_tslib.sh`
(Time-Series-Library, TimeKAN), and its patches, retain the licenses of those projects.
