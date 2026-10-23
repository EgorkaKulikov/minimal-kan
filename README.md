# minimal-kan

Русская версия: [README.ru.md](README.ru.md)

Research prototype of **Kolmogorov–Arnold network (KAN) layers whose edge functions are quadratic minimal splines**. The repository contains two code sets that share `src/`:

**(a) Minimal-spline KAN layer** (flat modules in `src/`):

* An edge function is a linear combination of a minimal-spline basis ω_j built on a uniform grid from a **generating vector function** (1, ρ, σ).
* Three families of generators are implemented:
  * polynomial `B`: (1, t, t²) — the special case that reproduces classical quadratic B-splines;
  * trigonometric `T`: (1, sin γt, cos γt);
  * hyperbolic `H`: (1, sh κt, ch κt) (general form (1, sh pt, ch qt)).
* Different generators may be used on the edges of the same layer (one per input coordinate).
* For a one-layer network the coefficients can be obtained by a **direct least-squares solve** instead of gradient training.
* The shape parameter (γ or κ) can be **estimated from data** (trainable parameter or a two-stage estimate).
* Everything is computed in `float64` with PyTorch; the basis is differentiable (autograd) with respect to inputs and shape parameters.

**(b) Package `kan2`** (`src/kan2/`) — special minimal splines and quasi-interpolatory parametrization of edge functions:

* An **arbitrary generating function** (1, ρ, σ) (`Custom`), with a numerical check of the Wronskian W = ρ′σ″ − σ′ρ″ on the extended grid.
* **Non-uniform grids**: uniform, Shishkin (refined at one or both ends), geometric, randomly perturbed.
* Six built-in families: `B` (1, t, t²), `T` (1, sin γt, cos γt), `H` (1, sh pt, ch qt), `EP` (1, e^{−pt}, e^{−qt}), `TE` (1, t, e^{−λt}), `ET` (1, e^{−αt} cos βt, e^{−αt} sin βt).
* **Numerically stable formulas at large λh** (no e^{+λh} cancellation for `TE` and `EP`) and an independent **mpmath reference** (`reference_mp`) used by the tests.
* **Quasi-interpolation operators** c = Λv: projection type `theta`, `schoenberg`, `interp`, `nodes`.
* KAN layers with edges parametrized **by coefficients or by nodal values** (`EdgeSpec(param='coef' | 'nodal')`, c = Λv for `nodal`); different generators and grids on the edges of one layer.
* Competitors in the same "edge basis" interface: cubic B-splines, Chebyshev polynomials, Fourier series, Gaussian RBF, and an MLP with a width chosen for a given parameter budget.
* **Direct least squares** for an edge function and for linear second-order ODEs (collocation on the edge basis).

## Installation

Requires **Python 3.12** (tested with 3.12.4).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The modules in `src/` import each other by short name (`from minimal_spline_basis import ...`); there is no package to install — put `src/` on `sys.path` (the tests and experiment scripts do this themselves). The package `kan2` is imported from the same directory (`from kan2 import ...`); its modules import each other relatively.

## Minimal example

`examples/quickstart.py`, run from the repository root:

```python
import sys; sys.path.insert(0, "src")
import torch
from minimal_spline_basis import BasisConfig, MinimalSplineBasis
from kan_layer import MinimalSplineKANLayer
from lsq_fit import lsq_fit_edge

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

Actual output:

```text
basis: (5, 12) partition of unity: [1.0, 0.9999999999999999, 1.0, 0.9999999999999999, 1.0000000000000004]
layer output: (4, 3) trainable: 72
[E0] T(gamma=4) n=10 [-1,1] h=0.2 shift=True eval=auto dtype=torch.float64  n_basis= 12  rmse=8.5805e-16  linf=3.5527e-15  cond=6.88e+00
[E0] B n=10 [-1,1] h=0.2 shift=True eval=auto dtype=torch.float64  n_basis= 12  rmse=2.6649e-03  linf=5.5497e-03  cond=6.86e+00
```

The target lies in the span of the `T` generator, so the direct fit is exact to rounding (≈1e-15), whereas quadratic B-splines with the same number of coefficients leave an error of ≈3e-3.

## kan2 quickstart

`examples/quickstart_kan2.py`, run from the repository root:

```python
import sys; sys.path.insert(0, "src")
import torch
from kan2 import (MinimalSplineBasis, TExp, ExpTrig, Trig, Poly, make_qi, EdgeSpec, KAN2,
                  CubicBSplineBasis, fit_edge, grids)

x = grids.shishkin_left(16, 1e-3)                      # Shishkin grid on [0,1], refined at x=0
te = TExp(1000.0)                                      # generator (1, t, e^{-1000 t})
B = MinimalSplineBasis(x, te)                          # Wronskian is checked on construction
t = torch.linspace(0, 1, 2001, dtype=torch.float64)
print("TE basis:", tuple(B.eval(t).shape), "max|sum-1|:", float((B.eval(t).sum(-1) - 1).abs().max()))

f = lambda s: 1 + s - torch.exp(-1000 * s)            # boundary layer of width 1e-3 at x=0
for name, basis in [("TE(1000)", MinimalSplineBasis(x, TExp(1000.0))),
                    ("B on Shishkin", MinimalSplineBasis(x, Poly())),
                    ("cubic B-spline", CubicBSplineBasis(15, 0.0, 1.0))]:
    c, _ = fit_edge(basis, t, f(t))                    # direct least squares for one edge
    err = (basis.eval(t) @ c - f(t)).abs().max()
    print(f"{name:15s} n_basis={basis.n_basis:2d}  max error={float(err):.2e}")

Q = make_qi("theta", MinimalSplineBasis(grids.uniform(10, -1.0, 1.0), ExpTrig(0.5, 3.0)))
print("theta QI:", tuple(Q.matrix().shape), "points:", Q.points().numel())

spec = EdgeSpec(Trig(2.0), n=8, param="nodal", qi_kind="theta")   # edges stored as nodal values
net = KAN2([2, 3, 1], spec)
z = torch.rand(5, 2, dtype=torch.float64) * 2 - 1
print("KAN2 output:", tuple(net(z).shape), "trainable:", sum(p.numel() for p in net.parameters()))
```

Actual output:

```text
TE basis: (2001, 18) max|sum-1|: 1.1102230246251565e-16
TE(1000)        n_basis=18  max error=7.99e-15
B on Shishkin   n_basis=18  max error=3.31e-03
cubic B-spline  n_basis=18  max error=8.19e-01
theta QI: (12, 21) points: 21
KAN2 output: (5, 1) trainable: 153
```

The target 1 + t − e^{−1000t} has a boundary layer of width 10⁻³ at t = 0 and lies in the span of the `TE(1000)` generator, so on the same Shishkin grid the `TE` fit is exact to rounding, quadratic B-splines (`Poly`) leave ≈3e-3, and cubic B-splines on a uniform grid with the same number of coefficients do not resolve the layer. The last two lines build the `theta` quasi-interpolation matrix Λ (12 coefficients from 21 point values) for an `ET` basis and a two-layer `KAN2` whose edges are stored as nodal values.

## Modules

| Module | Purpose |
|---|---|
| `src/minimal_spline_basis.py` | `BasisConfig`, generating functions B/T/H and `MinimalSplineBasis`: values and derivatives of the basis ω_j (dense and sparse evaluation) |
| `src/gate.py` | Numerical gate that rejects degenerate basis configurations (e.g. γh near a multiple of π) |
| `src/kan_layer.py` | `MinimalSplineKANLayer`: KAN layer with minimal-spline edge functions; one generator per input coordinate is allowed |
| `src/kan_model.py` | `MinimalSplineKAN`: multilayer network Φ = Φ_{L-1} ∘ … ∘ Φ_0 |
| `src/lsq_fit.py` | `lsq_fit_edge`, `lsq_sweep`: direct least-squares fit of an edge function, no gradient training |
| `src/init_schemes.py` | `InitConfig`: initialization in coefficient space or in function space |
| `src/training.py` | Common training harness (identical conditions across bases), datasets, `set_determinism` |
| `src/targets.py` | Controlled set of model target functions (1D, additive, separable, compositional) |
| `src/shape_estimation.py` | Shape parameter from data: trainable γ/κ and a two-stage estimate |
| `src/baseline_kan.py` | External reference: cubic B-spline KAN (efficient-kan-like) |
| `src/competing_bases.py` | Competing structured bases for edge functions: Fourier, Sine, Chebyshev |
| `src/kan2/generating.py` | `GeneratingFunction` interface; `Poly` (B), `Trig` (T), `Custom` (user-defined ρ, σ and their derivatives); interval kernels |
| `src/kan2/families.py` | Exponential families `Hyp` (H), `ExpPair` (EP), `TExp` (TE), `ExpTrig` (ET) with overflow-free kernels |
| `src/kan2/_phi.py` | Scaled functions E_k(z, s) = e^{−s}φ_k(z) used by the exponential kernels |
| `src/kan2/wronskian.py` | Wronskian check on the extended grid (analytic bound for built-in families, sampling for `Custom`) |
| `src/kan2/grids.py` | Grids: uniform, Shishkin, geometric, randomly perturbed; outer nodes |
| `src/kan2/basis.py` | `MinimalSplineBasis(nodes, generating)` on an arbitrary grid: values and derivatives (dense and sparse), stable chain columns |
| `src/kan2/reference_mp.py` | mpmath reference of the basis (definition-level formulas, test oracle) |
| `src/kan2/qi.py` | `make_qi(kind, basis)`: quasi-interpolation operators `theta`, `schoenberg`, `interp`, `nodes` (matrix Λ, points, stencil) |
| `src/kan2/edge_spec.py` | `EdgeSpec`: generator, grid and parametrization (`coef` / `nodal`) of an edge; grouping of edges that share a basis |
| `src/kan2/layers.py`, `src/kan2/layer_ops.py` | `KANLayer2`, `KAN2`: KAN layers and networks on minimal splines with per-edge specifications |
| `src/kan2/competitors.py` | Competing edge bases: `CubicBSplineBasis`, `ChebyshevBasis`, `FourierBasis`, `GaussianRBFBasis` |
| `src/kan2/competitor_nets.py` | `BasisKANLayer` on any edge basis; `MLP` and width selection for a parameter budget |
| `src/kan2/lsq.py` | `fit_edge` (direct LSQ for an edge), `solve_linear_ode` (collocation LSQ for linear 2nd-order ODEs), error metrics |
| `src/kan2/implementation-notes.md` | Implementation notes for `kan2` (in Russian); specifications in `docs/kan2/algorithms/` |
| `reference/core_basis.py` | Independent NumPy reference implementation of the basis (used only by cross-reference tests) |
| `src/implementation-notes.md` | Implementation notes (in Russian) |

## Tests

```bash
cd tests
python -m pytest -q
```
Result on the reference machine (Apple silicon, 8 cores, Python 3.12.4, torch 2.13.0): **790 passed, 1 skipped, 3 warnings in ~70 s** (202 tests of the first code set and 588 tests of `kan2`, files `tests/test_kan2_*.py`). The skipped test (`test_kan2_fixes_r2.py`) checks a solver interface that has since changed; the property is covered by the ES1 rerun.
Tests write auxiliary output to `tests/raw/` (ignored by git). Files `tests/diag_*.py` and `tests/v2_baseline_gap.py` are standalone diagnostics, not collected by pytest (`v2_baseline_gap.py` full run ≈ 12 min).

Labels used in comments and test names: **TP-N** are the numbered properties of the basis checked by the tests (TP-1 partition of unity, TP-2 support, TP-3 reproduction of the generator, TP-4 C¹ smoothness, TP-5 derivatives vs autograd / finite differences, TP-6 coincidence with B-splines, TP-7 nonnegativity, TP-8 dense ≡ sparse, TP-9 shift (in)variance, TP-10 parameter budget, TP-11 reproducibility, TP-12 clipping log, TP-13/14 gate rejects / accepts). Other short labels (A1–A10 working assumptions, D1–D11 definitions, P/Q pre- and postconditions, W-/F- implementation warnings and failure modes, L-N known limitations) are anchors to the internal specification; the limitations are listed in `src/implementation-notes.md`.

## Experiments

### Experiments of the minimal-spline KAN layer

Scripts are in `experiments/scripts/`, raw results in `experiments/raw/`, LaTeX tables in `experiments/tables/`, figures in `experiments/figures/`. Step-by-step instructions and how to compare a rerun with the stored results: [REPRODUCE.md](REPRODUCE.md).

| Exp. | What it measures | Script(s) | Raw results (`experiments/raw/`) | Tables / figures | Approx. time |
|---|---|---|---|---|---|
| E0 | Approximation ceiling without training: direct LSQ for every target × basis cell; window in γ | `run_E0.py`, `make_tables.py`, `make_figures.py` | `E0-matrix.json`, `E0-run.txt` | `table-E0-diagonal.tex`, `table-E0-gamma-window.tex`, `table-E0-matrix.tex`, `fig-gamma-window.pdf` | ~20 s |
| E1 | The same target × basis matrix reached by gradient training, compared with the E0 ceiling | `run_E1.py`, `make_tables.py`, `make_figures.py` | `E1-matrix.json`, `E1-run.txt` | `table-E1-matrix.tex`, `fig-e1-vs-e0.pdf` | minutes¹ |
| E2 | Error versus number of grid nodes (without and with training); check of two anomalies seen in E1/E2 | `run_E2.py`, `check_anomalies.py`, `make_tables.py`, `make_figures.py` | `E2-curves.json`, `E2-run.txt`, `anomalies.txt` | `table-E2-nodes.tex`, `fig-error-vs-nodes.pdf` | minutes¹ |
| E3 | Computational cost of the T/H bases relative to B (forward/backward) with noise and measurement-order controls | `run_e3_cost.py`, `run_e3_cost_v2.py`, `run_e3_cost_v3.py`, `run_e3_order_control.py`, `make_tables_figures.py` | `e3-cost-v2.json`, `e3-cost-v2.txt`, `e3-cost-v3.json`, `e3-cost-v3.txt`, `e3-cost.json`, `e3-cost.txt`, `e3-order-control.json`, `e3-order-control.txt` | `table-e3-basis-overhead.tex`, `table-e3-external.tex`, `table-e3-order-control.tex`, `table-e3-width.tex`, `fig-e3-overhead.pdf` | ~4–6 min per script |
| E4 | Sensitivity to the shape parameter: detuning, required accuracy of γ/κ, two-regime decay of the gain with n | `run_e4_shape.py`, `run_e4_tolerance.py`, `run_e4_two_regimes.py`, `make_tables_figures.py` | `e4-shape.json`, `e4-shape.txt`, `e4-tolerance-lower.json`, `e4-tolerance.json`, `e4-tolerance.txt`, `e4-two-regimes.json`, `e4-two-regimes.txt` | `table-e4-detune.tex`, `table-e4-tolerance.tex`, `table-e4-two-regimes.tex`, `table-e4-width.tex`, `fig-e4-detune.pdf`, `fig-e4-tolerance.pdf` | ~4–6 min per script |
| E4b | Ablation of the initialization scheme and of the class of the initial function g₀ | `run_e4b_init.py`, `make_tables_figures.py` | `e4b-init.json`, `e4b-init.txt` | `table-e4b-init.tex` | ~4–6 min |
| E5 | Multivariate targets: additive, separable, compositional | `run_e5_multidim.py`, `make_tables_figures_e56.py` | `E5-multidim.json`, `E5-multidim.txt` | `table-E5-ceiling.tex`, `table-E5-gain.tex` | n/r |
| E5b | Depth as a factor; cost of the identity function not being representable in the T/H spaces | `run_e5b_depth.py`, `run_e5b_identity.py`, `make_tables_figures_e56.py` | `E5b-depth.json`, `E5b-depth.txt`, `E5b-identity.txt` | `table-E5b-identity.tex`, `fig-E5b-depth.pdf`, `fig-E5b-identity-cost.pdf` | identity: ~3 s; depth: n/r |
| E6 | Interpretability: recovery of the target structure in trained edge functions | `run_e6_interpret.py`, `make_tables_figures_e56.py` | `E6-curves.json`, `E6-interpret-final.txt`, `E6-interpret.json`, `E6-interpret.txt` | `table-E6-interpret.tex`, `fig-E6-edges.pdf` | n/r |
| E7 | Robustness to the aggregation rule; effect of target amplitude; why a larger training budget hurts at small amplitude | `run_e7_aggregation.py`, `run_e7_amplitude.py`, `run_e7_diag.py`, `make_tables_figures.py` | `e7-aggregation.json`, `e7-aggregation.txt`, `e7-amplitude.json`, `e7-amplitude.txt`, `e7-diag.json`, `e7-diag.txt` | `table-e7-amplitude.tex`, `fig-e7-amplitude.pdf` | ~4–6 min per script |
| E8 | Estimating the shape parameter from data: trainable γ/κ, two-stage estimate, failure modes | `run_e8_shape.py`, `run_e810_fixups.py`, `make_tables_figures_e810.py` | `E8-shape.json`, `E8-shape.txt`, `E810-fixups.json`, `E810-fixups.txt` | `table-e8-estimate.tex`, `table-e8-failure.tex`, `table-e8-practicality.tex`, `fig-e8-grad-decay.pdf`, `fig-e8-joint.pdf`, `fig-e8-window.pdf` | n/r |
| E9 | Competing structured bases for edge functions (Fourier, Sine, Chebyshev) | `run_e9_competing.py`, `make_tables_figures_e810.py` | `E9-competing.json`, `E9-competing.txt` | `table-e9-cat-A.tex`, `table-e9-cat-B.tex`, `table-e9-cat-C.tex`, `table-e9-cat-D.tex`, `table-e9-layer-scan.tex`, `fig-e9-categories.pdf`, `fig-e9-heatmap.pdf`, `fig-e9-layer-scan.pdf` | n/r |
| E10 | Analysis of the anomaly on the `add2d_harm` target | `run_e10_anomaly.py`, `make_tables_figures_e810.py` | `E10-anomaly.json`, `E10-anomaly.txt` | `table-e10-anomaly.tex`, `table-e10-budget.tex`, `table-e10-h1-multiseed.tex`, `fig-e10-anomaly.pdf` | n/r |
| E11 | Model boundary-value problem solved by a minimal-spline KAN (collocation; LSQ vs training; detuning) | `run_e11_bvp.py`, `run_e11_revision.py`, `run_e11_revision2.py` | `E11-bvp.json`, `E11-bvp.txt`, `E11-revision.json`, `E11-revision.txt`, `E11-revision2.json`, `E11-revision2.txt` | `table-e11-budget.tex`, `table-e11-bvp.tex` | a few minutes (main run) |
| E12 | Different generators on the edges of one layer (n up to 320, dense parameter scan, stability) | `run_e12_hetero.py`, `run_e12_revision.py` | `E12-hetero.json`, `E12-hetero.txt`, `E12-revision.json`, `E12-revision.txt`, `E12-scan-all-n.json` | `table-e12-hetero.tex`, `table-e12-scan.tex`, `table-e12-select.tex` | n/r |
| E13 | Direct LSQ solution versus gradient training for a one-layer network (L = 1), incl. an exactly matched configuration | `run_e13_direct.py`, `run_e13_matched.py` | `E13-direct.json`, `E13-direct.txt`, `E13-matched.json`, `E13-matched.log`, `E13-matched.txt`, `E13-run.log` | `table-e13-direct.tex` | ~40 min + ~6 min |
| E14 | Wall-clock training time (machine-dependent) | `run_e14_timing.py` | `E14-timing.json`, `E14-timing.txt` | `table-e14-timing.tex` | ~4 min |
| E15 | Numerical stability: conditioning vs the dimensionless shape scale, origin shift, working ranges, mpmath control | `run_e15_stability.py`, `run_e15_scale.py` | `E15-scale.json`, `E15-scale.txt`, `E15-stability.json`, `E15-stability.txt` | `table-e15-range.tex`, `table-e15-scale.tex`, `table-e15-shift.tex`, `table-e15-stability.tex` | ~3 min + ~2 min |
| E16 | Structural classes of target functions; L = 2 rows on an extended set of seeds | `run_e16_structure.py`, `run_e16_l2_seeds.py`, `make_tables_e16.py` | `E16-l2-seeds.json`, `E16-l2-seeds.txt`, `E16-structure.json`, `E16-structure.txt` | `table-e16-l2.tex`, `table-e16-mixed.tex`, `table-e16-structure.tex` | n/r |

¹ The E0–E2 block takes ≈ 19 min in total on the reference machine. n/r — not recorded. Times are for the reference machine (8 cores, CPU only). `raw/probe*.txt` are logs of exploratory probes whose scripts are not included.

### Experiments of `kan2`

Scripts are in `experiments/scripts/kan2/`, raw results in `experiments/raw/kan2/`, Markdown tables in `experiments/tables/kan2/`; frozen plans, result reports (in Russian) and reproducibility notes are in `docs/kan2/`. The reports cite paths of the original working layout: `raw/…` = `experiments/raw/kan2/…`, `scripts/…` = `experiments/scripts/kan2/…`, `plans/…` = `docs/kan2/plans/…`. Times: wall-clock of single runs, or the sum of part times for batches run 4 parts in parallel (2 threads each).

| Exp. | What it measures | Script(s) (`experiments/scripts/kan2/`) | Raw results (`experiments/raw/kan2/`) | Approx. time |
|---|---|---|---|---|
| ES1 | Boundary layer −εu″ + u′ = f: collocation on TE/EP vs B, cubic B-splines, Chebyshev on uniform, Shishkin and geometric grids | `run_es1.py`, `es_common.py`, `es_exact.py`, `make_tables_es.py`, `summarize_es*.py` | `ES1-bl-a.json`, `ES1-bl-b.json`, `ES-summary.txt`, `ES-summary-r4.txt` (tables `experiments/tables/kan2/ES1-*.md`) | ~16 s |
| ES2 | Recovery of an explicit analytic form from data: shape-parameter search θ̂ and an STLSQ baseline | `run_es2.py`, `es24_common.py`, `search_theta.py`, `es2_stlsq.py`, `stlsq_*.py`, `rerun_es24.sh`, `summarize_es24.py` | `ES2-*.json`, `ES24-summary-A22.txt`, `ES24-integrity-A22.txt` | ~83 min (12 parts) |
| ES3 | Linear ODEs with closed-form solutions solved by collocation LSQ | `run_es3.py`, `es_exact.py` | `ES3-odes.json` (table `ES3-odes.md`) | ~2 s |
| ES4 | Regimes of the shape parameter: fixed, detuned, estimated from data | `run_es4.py`, `es4_lib.py`, `rerun_es24.sh` | `ES4-f1.json`, `ES4-f2.json`, `ES4-ET.json` | ~4 min (3 parts) |
| ES5 | Model PDEs with exact solutions; separable sums Σ f_r(x) g_r(y) in [2, 2R, 1] networks; special generators vs B, cubic, MLP | `run_es5.py`, `es5_problems.py`, `es5_models.py`, `es5_train.py`, `es5_deterministic.py`, `rerun_es5.sh`, `summarize_es5.py` | `ES5-*.json`, `ES5-summary.txt` | ~79 min (58 parts) |
| EQ1 | Parametrization by coefficients vs by nodal values (`coef` / `nodal`): conditioning, training, regularization | `run_eq1.py`, `eq_common.py`, `eq1_reg.py`, `summarize_eq1.py` | `EQ1-*.json`, `EQ1-summary.txt` | a: ~16 s per n; b: ~72 s; c: ~81 s |
| EC1 | Number of parameters to reach a tolerance (direct LSQ): special generators vs B, cubic B-splines, Chebyshev, Fourier, RBF | `run_ec1.py`, `ec1_*.py`, `rerun_ec.sh`, `summarize_ec1.py` | `EC1-*.json`, `EC1-all.json`, `EC1-cache/`, `EC1-summary.txt` | ~5 min (20 parts) |
| EC2 | Training time and stability against the competitors (incl. MLP); separate timing runs | `run_ec2.py`, `ec2_*.py`, `rerun_ec.sh`, `summarize_ec2.py` | `EC2-*.json`, `EC2t-*.json`, `EC2-summary.txt` | ~28 min (45 parts) + ~1 min timing |
| EC3 | Structure of the target in trained edge functions of [2, 2, 1] / [2, 4, 1] networks | `run_ec3.py`, `ec3_*.py`, `rerun_ec.sh`, `summarize_ec3.py`, `ec3_sep_extended.py` | `EC3-*.json`, `EC3x-*.json`, `EC3x-*.npz`, `EC3-summary.txt`, `EC3-sep-extended.txt` | ~2.8 h (37 parts) + ~7 min (EC3x) |
| EC4 | Classification of problems and regimes by a frozen rule over EC1–EC3, ES (no new runs) | — | — (`docs/kan2/reports/classification-EC4*.md`) | — |
| EX1 | Gaussian RBF with a fitted width (RBF-w) as an additional competitor in the EC1 cells | `run_ex1.py`, `ex1_*.py`, `rerun_ex.sh` | `EX1-all.json` | ~41 s |
| EX2 | Full class EC5: LSQ and [1, 1] training, interpretability of the recovered formula, timing | `run_ex2.py`, `ex2_*.py`, `rerun_ex.sh` | `EX2-*.json` | ~5.5 min (4 parts) + 10 s timing |
| EX3 | Extended families of exact representations for stored first-layer edges | `run_ec3.py --save-edges`, `ex3_*.py`, `rerun_ex.sh`, `summarize_ex.py` | `EC3x-EX3_*.json`, `EC3x-EX3_*.npz`, `EX3-extended.txt`, `EX-summary.txt` | ~12 min (16 parts) |
| xcheck | Whether the collocation residual J(λ) = min_c ‖Rc − y‖² identifies the shape parameter λ (no data) | `xcheck_vika.py`, `xcheck_vika_p2.py` | `xcheck-vika.txt` | n/r |

Numerical checks used in the proofs of the second code set are in `experiments/scripts/kan2/proofs/` (mpmath and sympy; outputs in `experiments/raw/kan2/proofs/`). How to rerun the batches and compare with the stored results: [REPRODUCE.md](REPRODUCE.md#7-kan2-experiments).

### Experiments of the ML paper (grant-kan)

Code and data for `<authors>`, *`<title of the ML paper>`*, Pattern Analysis and Applications, `<year>`, DOI `<...>`. Protocols were frozen before the full runs; the paper cites them by version. All experiments live in `experiments/grant_kan/<id>/` (scripts, `raw/`, `PROVENANCE*`, generated tables); shared drivers are in `experiments/grant_kan/common/`, LaTeX generators in `experiments/grant_kan/paper_gen/`.

**Setup.** The same venv as above (`requirements.txt`). The forecasting experiment T-ML-11 additionally needs the Time-Series-Library and TimeKAN at pinned commits with our patches, and the packages of `requirements-tslib.txt`:

```bash
.venv/bin/pip install -r requirements-tslib.txt   # T-ML-11 only (versions of the venv of the full run)
bash tools/setup_tslib.sh                         # third_party/: TSLib @ 4e938a1, TimeKAN @ 3a7c366 + patches
# offline / mirror: TSLIB_URL=<clone> TIMEKAN_URL=<clone> bash tools/setup_tslib.sh
```

`tools/setup_tslib.sh` applies `experiments/grant_kan/T-ML-11/patches/` (seed patch, `models/CalendarKAN.py` with its `run.py` arguments, progress logging; for TimeKAN the same seed rule and the last incomplete test batch kept — see `patches/README.md`). The datasets are not downloaded: put `ETTh1.csv` and `ETTm1.csv` into `third_party/Time-Series-Library/dataset/ETT-small/`.

**Regenerating tables and figures from the stored raw data** (no training; about 12 s for everything):

```bash
.venv/bin/python tools/reproduce_paper.py --list              # paper item -> run, raw, provenance, analysis, generator
.venv/bin/python tools/reproduce_paper.py --target T-ML-12c   # one experiment
.venv/bin/python tools/reproduce_paper.py --target all        # all; --manuscript DIR also compares with DIR
```

`--target` reruns the analysis and the generator of an experiment on the committed raw data, writes into a temporary directory and compares every output with the stored copy; it never starts a full run (it prints the command). Outcomes (win / loss / equivalence / not established) are taken from the analysis JSON, never recomputed by a generator.

| Exp. | Directory (`experiments/grant_kan/`) | Full run (script paths relative to `experiments/grant_kan/`; `tools/` is at the repository root) | Analysis → generator | In the paper |
|---|---|---|---|---|
| T-ML-3 | `T-ML-3/`, `T-ML-3-rest/` | `python T-ML-3/tml3_p6.py --mode pilot --ladder 1\|2\|3 --init random-scaled …`; `sh T-ML-3-rest/run_rest.sh` (set `PY` at its top) | `analyse_ladder.py raw/p6-pilot-L*-scaled.jsonl` → `raw/ladder-analysis.json` | structure of trained edges (admission of targets) |
| T-ML-6 | `T-ML-6/` | `python T-ML-6/run_tml6_deriv.py --mode full --nproc 3`; supp.: `run_tml6_supp.py --mode supp` | `analyse_tml6.py` → `raw/analysis.json`, `tables/`; `gen_tml6_paper.py OUT` | derivatives with respect to the input (figure, supp. table) |
| T-ML-8 | `T-ML-8/` | `python T-ML-8/run_tml8_ep_et.py --mode full`; controls: `--mode controls` | `analyse_tml8.py` (output root: env `PAPER_ML`) → `raw/analysis.json`, `tab_tml8.tex`, `fig_tml8.pdf` | space selected from data (EP/ET); spline family under one layer |
| T-ML-11 | `T-ML-11/` | `bash tools/setup_tslib.sh`; `python T-ML-11/full_tml11.py --tag full --workers 3 --threads 2 --supp` | `analyse_tml11.py --mode full --tag full` (checks completeness first), `stats11.py` | calendar edges in long-term forecasting (ETTh1/ETTm1) |
| T-ML-12 | `T-ML-12/` | `python T-ML-12/scripts/run_tml12.py --mode full --nproc 3 --region-errors` | `analyse_tml12_L.py --mode full --hypotheses` → `raw/L/full-analysis.json`; `paper_gen/gen_tml12.py` | parameters to a given accuracy (vs B-splines and global bases) |
| T-ML-12L | `T-ML-12/` (same run) | — | `analyse_region12.py raw/L/full.jsonl --json OUT` → `raw/L/full-region12.json`; `paper_gen/gen_tml12L.py` → `tables/tml12L_{hl,local,sens}.tex` | error near kinks and peaks |
| T-ML-12c | `T-ML-12c/` | `python T-ML-12c/time12c.py --modes 1:f64,4:f64,1:f32,4:f32 --reps 30` (timing, plan `plan12c.py`; machine without other load) | `analyse12c.py` → `raw/analyse12c.json`; `paper_gen/gen_tml12c.py` → `tables/tml12c_cost.tex`, `tml12c_curves.{tex,pdf}` | evaluation cost at equal accuracy |
| T-ML-13 | `T-ML-13/` | `bash T-ML-13/run_full.sh` (two queues; set `PY` and `PYTHONPATH` at its top) | `analyse_t13.py` → `raw/analysis_t13.json`; `make_tables_t13.py` → `tables/` | sequences of tasks without stored data |
| E0, E4, E12 | `experiments/scripts/`, `experiments/raw/` | `run_E0.py`, `run_e4_tolerance.py`, `run_e4_tolerance_lower.py`, `run_e12_hetero.py`, `run_e12_scan_all_n.py` ([REPRODUCE.md](REPRODUCE.md)) | `make_tables*.py` | supplement (approximation ceiling, tolerance window); different generating functions on the edges |
| E5, E5b, E8, E13–E16 | as E0 | as in the table above | as above | `<to be completed after the re-run on the current code>` |

**Raw data and provenance.** Raw JSONL/JSON of every run are in `<id>/raw/` (T-ML-12: `raw/L/`). Every full run carries a provenance record, written at launch by `python tools/write_provenance.py --run-dir <dir> --cmd "<command>"`: `PROVENANCE.md`/`.json` (commit, branch, dirty flag, `git status`, sha256 of untracked code, package versions, platform, thread variables) and, for a dirty tree, `PROVENANCE.diff`. Files: `T-ML-6/PROVENANCE*.{md,diff}`, `T-ML-8/PROVENANCE.md`, `T-ML-11/raw/PROVENANCE-full.*`, `T-ML-12/PROVENANCE-*`, `T-ML-12c/raw/PROVENANCE*`, `T-ML-13/PROVENANCE-full.*`, `T-ML-3-rest/PROVENANCE.md`; older runs also keep `raw/*-meta.json`. Runs made before the tool existed carry reconstructed records (T-ML-6: diff recovered; T-ML-8: diff not recoverable). Planning estimates of CPU time (Apple silicon, 8 cores): T-ML-12 ≈ 185 h, T-ML-11 ≈ 110–130 h, T-ML-13 ≈ 22 h, T-ML-12c ≈ 5 h.

## Paper

Two manuscripts in preparation (special minimal splines on KAN edges; quasi-interpolation parametrization of edge functions).

ML paper (grant-kan): `<authors>`, *`<title of the ML paper>`*, Pattern Analysis and Applications, `<year>`, DOI `<...>`; archived release of this repository: `<Zenodo DOI>`.

## Citation

Citation information will be added when the paper is published.

## License

MIT License, see [LICENSE](LICENSE). Third-party code fetched by `tools/setup_tslib.sh` (Time-Series-Library, TimeKAN) and the patches applied to it remain under the licenses of those projects.
