# Golden fixtures of the former implementations

These files replace the frozen former code (`tests/library/legacy/mk_legacy`, `minimal_kan.core`,
`minimal_kan.kan2`, `minimal_kan.bench.grant_bench`, `experiments/paper-ml/common`, the T-ML-12c/T-ML-13
scripts) as the "former" side of the parity tests, so that those tests keep their strength after the former
code is removed (arch-restructure phase 5).

* `make_golden.py` produced every fixture. Each section mirrors the former side of one parity test verbatim:
  the same inputs, seeds and call order, the same former function. It only runs at the commit recorded as
  `generated_at_commit` in each JSON file (later commits no longer contain the former modules).
* `<name>.npz` holds arrays (outputs, coefficients, gradients, data); `<name>.json` holds the commit,
  `source` (which former modules), the torch/numpy versions and `values` (counts, names, scalars).
* The tests compare the new implementation with these values at the tolerances they had against the former
  code (1e-12 for values, 1e-10 for gradients, exact equality where the code was moved unchanged).
* Fixtures under `tests/bench_pkg/data/golden/` are made by the same script (stats, targets, training loops,
  T-ML-12 lattice/targets/edge columns, E0/E4/E5/E16 targets).

## Platform: regression on the reference platform only

The fixtures are bit-exact records made on the reference platform (macOS arm64, torch 2.13, numpy and the
other versions in `requirements-paper.lock.txt`). On another BLAS / libm / torch build the same
computation differs in the last bits (CI, Linux x86 with torch 2.15: normalised targets differ at 1e-16,
initial weights and training at rounding level), so a comparison with them is a regression check on the
reference platform. Every test that uses a golden object (the loaders `mk_golden` / `bench_pkg._golden` or
the data they return) is marked `reference_platform` automatically by `tests/conftest.py`; CI deselects
these tests. What must hold on every platform is checked by tests without fixtures: basis identities, shapes,
parameter counts, gradients, determinism for one seed, convergence of training
(`tests/library/baselines/test_baselines_properties.py`, `tests/bench_pkg/test_targets_training_properties.py`,
`tests/library/nn/test_nn_behaviour.py`, the mpmath/refinement/QI tests in `tests/library/basis|fit`).

| fixture | former code | tests |
|---|---|---|
| `nn` | core MinimalSplineKANLayer/MinimalSplineKAN, kan2 KANLayer2/KAN2 (mk_legacy) | tests/library/nn/test_nn_equivalence.py |
| `baselines_bases` | core.competing_bases, kan2.competitors, bench.baseline_kan, grant_bench.sparse_bspline | tests/library/baselines/test_bases_parity.py |
| `baselines_layers` | the same layers + grant_bench edges_own, kan2 competitor nets, T-ML-12c ChebVecLayer | tests/library/baselines/test_layers_parity.py |
| `baselines_mlp` | kan2 / grant_bench MLPs, T-ML-13 t13core, grant_bench edges_ext (efficient-kan, pykan) | tests/library/baselines/test_mlp_and_external.py |
| `basis_fit` | core basis, lsq_fit, shape_estimation, shape_derivative; kan2 lsq, qi | tests/library/basis/test_basis_package.py, tests/library/fit/* |

Generated on macOS arm64; values are compared at 1e-12 relative to max(1, |value|), the same bound as
before, so no platform marker is needed (CI runs them).
