# minimal-kan

Kolmogorov–Arnold networks (KAN) whose edge functions are **quadratic minimal splines**. An edge is a
linear combination of a minimal-spline basis built from a generating vector function (1, ρ, σ): the
generating space of the edge (polynomial, trigonometric, hyperbolic, exponential, damped oscillatory or
user-defined) is chosen for the data, while the basis keeps local support (three nonzero functions at any
point) on uniform or non-uniform grids. Values and derivatives with respect to the input and to the shape
parameter cost the same per input point for any number of grid intervals. Everything is computed in
`float64` with PyTorch.

## Installation

Python 3.12 (tested with 3.12.4), CPU only.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,bench]"    # library + pytest, ruff and the external baselines
.venv/bin/pip install -e bench             # experiment base (package minimal_kan_bench, command mkbench)
```

`pip install -e .` alone installs the library with its runtime dependencies (torch, numpy, mpmath); scipy
and matplotlib come with the experiment base. Neither package is published on PyPI: the experiment base
requires `minimal-kan>=2.0,<3`, so install both from the same checkout as above (a wheel of `bench/` alone
cannot resolve the library). Extras, the exact environment of the stored runs and the third-party code of the forecasting
experiment: [docs/installation.md](docs/installation.md).

## Quick start

[`examples/quickstart.py`](examples/quickstart.py):

```python
import torch

from minimal_kan.basis import Hyp, MinimalSplineBasis, Poly, Trig, grid
from minimal_kan.fit import lsq_fit_function
from minimal_kan.nn import EdgeSpec, KANLayer

nodes = grid.uniform(10, -1.0, 1.0)
trig = MinimalSplineBasis(nodes, Trig(4.0))            # generator (1, sin 4t, cos 4t)
t = torch.linspace(-1, 1, 5, dtype=torch.float64)
w = trig.dense(t)                                      # (5, n+2) basis values

edges = [EdgeSpec(Trig(4.0), n=10), EdgeSpec(Hyp(3.0, 3.0), n=10)]   # one generator per input
layer = KANLayer(2, 3, edges)
x = torch.rand(4, 2, dtype=torch.float64) * 2 - 1
print(tuple(layer(x).shape), layer.n_trainable())

f = lambda s: 1 + torch.sin(4 * s) - 0.5 * torch.cos(4 * s)      # lies in the T-space
print(lsq_fit_function(trig, f))                                  # direct least squares
print(lsq_fit_function(MinimalSplineBasis(nodes, Poly()), f))     # quadratic B-splines
```

The target lies in the span of the `T` generator, so the direct fit is exact to rounding
(`linf=3.6e-15`), whereas quadratic B-splines with the same 12 coefficients leave `linf=5.5e-03`.
[`examples/quickstart_layers.py`](examples/quickstart_layers.py) shows a non-uniform (Shishkin) grid with
the generator (1, t, e^{-λt}), quasi-interpolation and a KAN whose edges are stored by nodal values.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/minimal_kan/`](src/minimal_kan) | Library: spline bases and grids (`basis`), KAN layers (`nn`), fitting and refinement (`fit`), and comparison models (`baselines`) |
| [`bench/`](bench) | Experiment runner and the `mkbench` command |
| [`experiments/`](experiments) | Protocols, configurations, and stored results; see the [experiment index](experiments/INDEX.md) |
| [`tests/`](tests) | Library, benchmark, and mathematical checks |
| [`tools/`](tools) | Reproduction, data verification, and setup scripts |

See the [architecture guide](docs/architecture.md) for package boundaries and dependencies.

## Experiments

```bash
mkbench list                                   # task types, methods, targets, metrics, experiments
mkbench verify experiments/lsq-accuracy-ceiling   # re-run the analysis on the stored data, compare
mkbench verify --all                           # the same for every experiment (numbers and verdicts)
mkbench run <name> --workers 4                 # run (or resume) an experiment
mkbench resample <name> --cells 4 --seeds 1    # re-train a sample of stored jobs, compare
```

Experiments are addressed by directory, name or alias (`mkbench verify E0`). The results are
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

For the experiments in the Mini-KAN v23 manuscript by E. K. Kulikov, A. A. Makarov, and K. A. Shishin,
see the [reproduction guide](docs/reproduce-mskan.md). To cite the software, use [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE). Institutional context is recorded in [NOTICE.md](NOTICE.md). Third-party code fetched by `tools/setup_tslib.sh` (Time-Series-Library, TimeKAN) and the patches applied to it remain under the licenses of those projects.
