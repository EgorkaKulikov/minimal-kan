# The `kan2` package and its experiments

`minimal_kan.kan2` implements special minimal splines and the quasi-interpolatory parametrization of
edge functions. It is independent of `minimal_kan.core` and is not used by the ML paper.

## Package

* Generating functions: `Poly` (B), `Trig` (T), `Hyp` (H), `ExpPair` (EP), `TExp` (1, t, e^{−λt}),
  `ExpTrig` (ET) and `Custom` (user-defined ρ, σ with derivatives); the Wronskian is checked on the
  extended grid (`wronskian`). The exponential families use overflow-free kernels.
* Grids (`grids`): uniform, Shishkin (refined at one or both ends), geometric, randomly perturbed.
* `MinimalSplineBasis(nodes, generating)` on an arbitrary grid: values and derivatives, dense and
  sparse; `reference_mp` is an mpmath reference used by the tests.
* `make_qi(kind, basis)`: quasi-interpolation operators `theta`, `schoenberg`, `interp`, `nodes`
  (`QIOperator`: matrix Λ, points, stencil).
* `EdgeSpec(generating, n, param="coef" | "nodal", ...)`, `KANLayer2`, `KAN2`: KAN layers and networks
  whose edges are stored by coefficients or by nodal values (c = Λv). With `param="nodal"` and a
  trainable shape parameter, Λ is rebuilt automatically on the next forward pass after the shape
  parameter changes (Λ itself carries no gradient).

### Admissible shape parameters

Checked against `reference_mp` in `tests/kan2/test_kan2_shape_sweep.py`.

| Family | Admissible range | Accuracy vs mpmath | Outside the range |
|---|---|---|---|
| `Trig(γ)` | γ·h_max ≤ 2π − 0.05 (`Trig.GH_MARGIN`) | ≤ 1e-12 for γh ∈ [1e-6, 2π − 0.1] | `ValueError` at construction when `check=True`: the basis is degenerate at γh = 2πm (chain denominators vanish; the Wronskian −γ³ does not detect it) and grows like 1/(2π − γh) near it |
| `Hyp(p, q)`, p = q | κh ≤ 100 tested | ≤ 1e-14 | — |
| `Hyp(p, q)`, p < q | q·h ≤ 50 tested, p/q ∈ [0.1, 0.9] | ≤ 1e-14 | non-shift-invariant: global frame with kernels normalised by e^{−(p+q)|x|} (no overflow for q·|x| > 700) |
* Competitor bases in the same interface: `CubicBSplineBasis`, `ChebyshevBasis`, `FourierBasis`,
  `GaussianRBFBasis`; `BasisKANLayer` on any edge basis; `MLP`.
* `fit_edge` (direct least squares for an edge) and `solve_linear_ode` (collocation least squares for
  linear second-order ODEs); `evaluate`.

Example: [`examples/quickstart_kan2.py`](../examples/quickstart_kan2.py). Algorithms and the
implementation contract: [`docs/kan2/algorithms/`](kan2/algorithms/); implementation notes (in Russian):
`src/minimal_kan/kan2/implementation-notes.md`.

## Experiments

Scripts are in `experiments/kan2/scripts/`, raw results in `experiments/kan2/raw/`, Markdown tables in
`experiments/kan2/tables/`. Every script imports `_paths.py`, which points to these directories, so the
working directory does not matter. Per-experiment reproducibility notes (in Russian):
[`docs/kan2/reproducibility/`](kan2/reproducibility/). The notes record the commands as they were run in the original working layout:
`papers/new-kan2/experiments/scripts/…` and `experiments/raw/…` there mean `experiments/kan2/scripts/…` and
`experiments/kan2/raw/…`; the interpreter `.venv-kan/bin/python` is the venv of this repository. Frozen plans and result reports are kept in
`archive/docs/kan2/{plans,reports}/`; in those files `raw/…`, `scripts/…`, `plans/…` mean
`experiments/kan2/raw/…`, `experiments/kan2/scripts/…`, `archive/docs/kan2/plans/…`.

| Exp. | What it measures | Main scripts | Time |
|---|---|---|---|
| ES1 | boundary layer −εu″ + u′ = f: collocation on TE/EP vs B, cubic B-splines, Chebyshev | `run_es1.py`, `make_tables_es.py` | ~16 s |
| ES2 | recovery of an explicit analytic form from data; STLSQ baseline | `run_es2.py`, `rerun_es24.sh` | ~83 min (12 parts) |
| ES3 | linear ODEs with closed-form solutions | `run_es3.py` | ~2 s |
| ES4 | regimes of the shape parameter: fixed, detuned, estimated | `run_es4.py`, `rerun_es24.sh` | ~4 min |
| ES5 | model PDEs; separable sums in [2, 2R, 1] networks | `run_es5.py`, `rerun_es5.sh` | ~79 min (58 parts) |
| EQ1 | coefficients vs nodal values: conditioning, training, regularization | `run_eq1.py` | ~3 min |
| EC1 | parameters to reach a tolerance (direct least squares) vs competitors | `run_ec1.py`, `rerun_ec.sh` | ~5 min (20 parts) |
| EC2 | training time and stability vs competitors (incl. MLP) | `run_ec2.py`, `rerun_ec.sh ec2`, `ec2t` | ~28 min + 1 min |
| EC3 | structure of the target in trained edges of [2, 2, 1] / [2, 4, 1] networks | `run_ec3.py`, `rerun_ec.sh ec3`, `ec3x` | ~2.8 h + 7 min |
| EX1–EX3 | RBF with a fitted width; full class EC5; extended exact representations | `rerun_ex.sh ex1`, `ex2`, `ex3`, `ex2t` | ~41 s, ~5.5 min, ~12 min |

### Batches

Batch scripts (run from `experiments/kan2/scripts/`) take the interpreter from `PY` (default `python3`)
and the variables `P` (parts in parallel, default 4), `NT` (threads per part, default 2), `TMAX` (time
limit per part, seconds). Logs go to `experiments/kan2/raw/logs/` (ignored by git). `--list` prints part
→ command without running anything. **Running a batch overwrites the stored raw files with the same
name**; EC1–EC3 resume from what is stored, so move the stored files away to recompute from scratch.

```bash
cd experiments/kan2/scripts
bash rerun_es24.sh          # ES2 + ES4
bash rerun_es5.sh           # ES5 main (bash rerun_es5.sh double: doubled budget)
bash rerun_ec.sh            # EC1; groups ec2, ec2t, ec3, ec3x
bash rerun_ex.sh ex1        # then ex2, ex3, ex2t (in this order)
bash rerun_ec.sh --list ec3 # dry run
```

Timing runs (`ec2t`, `ex2t`) must run alone: they refuse to start if other experiment processes are
running.

### Summaries and comparison

The summary scripts (`summarize_es*.py`, `summarize_eq1.py`, `summarize_ec1.py`, `summarize_ec2.py`,
`summarize_ec3.py`, `summarize_ex.py`, `ex3_extended.py`, `make_tables_es.py`) read only the stored raw
files and do not train. To compare a rerun, run them on the new raw files and `git diff` the summaries.
Tolerances are as in [reproduce-paper-ml.md](reproduce-paper-ml.md#4-comparing-a-rerun-with-the-stored-results).
Exact command lines of every stored run are in the `stamp` of the JSON files and in
`docs/kan2/reproducibility/`. Numerical checks used in the proofs are in
`experiments/kan2/scripts/proofs/` (outputs in `experiments/kan2/raw/proofs/`).
