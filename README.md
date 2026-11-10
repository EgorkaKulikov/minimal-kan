# minimal-kan

Русская версия: [README.ru.md](README.ru.md)

Kolmogorov–Arnold networks (KAN) whose edge functions are **quadratic minimal splines**. An edge is a
linear combination of a minimal-spline basis built from a generating vector function (1, ρ, σ): the
space of pieces of the edge (polynomial, trigonometric, hyperbolic, exponential, damped oscillatory)
is chosen from data, while the basis keeps local support. Values and derivatives with respect to the
input and to the shape parameter cost the same per input point for any number of grid intervals.
Everything is computed in `float64` with PyTorch.

## Installation

Python 3.12 (tested with 3.12.4), CPU only.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .                 # the library
.venv/bin/pip install -e ".[dev,bench]"    # + pytest, ruff and the bench needed by the test suite
```

The forecasting experiment of the ML paper also needs the Time-Series-Library and TimeKAN at pinned
commits with our patches: see [docs/installation.md](docs/installation.md).

## Minimal example

[`examples/quickstart.py`](examples/quickstart.py):

```python
import torch
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
from minimal_kan.core.kan_layer import MinimalSplineKANLayer
from minimal_kan.core.lsq_fit import lsq_fit_edge

trig = BasisConfig(family="T", n=10, gamma=4.0)        # generator (1, sin 4t, cos 4t)
hyp = BasisConfig(family="H", n=10, p=3.0, q=3.0)      # generator (1, sh 3t, ch 3t)
t = torch.linspace(-1, 1, 5, dtype=torch.float64)
w = MinimalSplineBasis(trig).basis(t)                  # (5, n+2) basis values
print("basis:", tuple(w.shape), "partition of unity:", w.sum(-1).tolist())

layer = MinimalSplineKANLayer(n_in=2, n_out=3, cfg=[trig, hyp])  # one generator per input
x = torch.rand(4, 2, dtype=torch.float64) * 2 - 1
print("layer output:", tuple(layer(x).shape), "trainable:", layer.n_trainable())

f = lambda t: 1 + torch.sin(4 * t) - 0.5 * torch.cos(4 * t)     # lies in the T-space
print(lsq_fit_edge(trig, f))                                    # direct least squares
print(lsq_fit_edge(BasisConfig(family="B", n=10), f))           # quadratic B-splines
```

The target lies in the span of the `T` generator, so the direct fit is exact to rounding
(`linf=3.6e-15`), whereas quadratic B-splines with the same 12 coefficients leave `linf=5.5e-03`.
The second example, [`examples/quickstart_kan2.py`](examples/quickstart_kan2.py), shows the `kan2`
package (arbitrary generating functions, non-uniform grids, quasi-interpolation).

## Repository map

| Path | Contents |
|---|---|
| `src/minimal_kan/core/` | the minimal-spline basis, KAN layer and network, direct least squares, shape-parameter selection and derivative, training harness, targets, competing global bases |
| `src/minimal_kan/bench/` | benches of the ML paper: B-spline KAN baseline, calendar KAN for forecasting, `grant_bench` (sweeps, statistics, sparse B-splines) |
| `src/minimal_kan/kan2/` | special minimal splines: arbitrary generating functions, non-uniform grids, quasi-interpolation, competitor bases |
| `experiments/paper-ml/` | experiments of the ML paper: one directory per experiment with `scripts/`, `raw/`, `tables/`, provenance |
| `experiments/kan2/` | experiments of the `kan2` package: `scripts/`, `raw/`, `tables/` |
| `experiments/PATHS-MOVED.md` | old path → new path after the October 2026 restructure |
| `tests/` | pytest suite |
| `tools/` | `reproduce_paper.py` (tables and figures from the stored raw data), `setup_tslib.sh`, provenance tools |
| `docs/` | installation, library guide, reproduction of the ML paper, `kan2` notes |
| `reference/` | independent NumPy implementation of the basis used by cross-reference tests |
| `archive/` | exploratory and superseded material kept for the record (see [archive/README.md](archive/README.md)) |

## Documentation

* [docs/math.md](docs/math.md) — generating spaces, support, admissible shape parameters, grid refinement.
* [docs/api.md](docs/api.md) — public API (`minimal_kan.core`, `minimal_kan.kan2`, the efficient-kan-compatible `KANLinear`).
* [docs/library.md](docs/library.md), [docs/kan2.md](docs/kan2.md) — library guides.

## Results

The results of the ML paper are the tables and figures stored under `experiments/paper-ml/<id>/tables/`
and `figures/`; [docs/reproduce-paper-ml.md](docs/reproduce-paper-ml.md) lists, for each experiment, the
command that regenerates them from the stored raw data and the full-run command, and
`tools/reproduce_paper.py --target all` recomputes the tables and compares them with the stored copies.
The repository makes no claims beyond those tables.

## Tests

```bash
.venv/bin/pip install -e ".[dev,bench]"
.venv/bin/python -m pytest -q                 # full suite
.venv/bin/python -m pytest -q -m "not slow"   # as in CI
```

## Papers

* E. Kulikov, A. Makarov. *Kolmogorov–Arnold networks with minimal-spline edges: matching the edge
  space to the target.* Manuscript in preparation. How to reproduce every table
  and figure: [docs/reproduce-paper-ml.md](docs/reproduce-paper-ml.md).
* The properties of the basis used here (existence on the grids in use, closed-form derivatives,
  identification of the shape parameter) are proved in a companion paper by the same authors.

Citation information will be added when the paper is published.

## License

MIT, see [LICENSE](LICENSE). Third-party code fetched by `tools/setup_tslib.sh` (Time-Series-Library,
TimeKAN) and the patches applied to it remain under the licenses of those projects.
