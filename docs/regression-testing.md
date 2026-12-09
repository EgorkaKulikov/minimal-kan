# Regression protection for refactoring

The ordinary `CI` workflow still runs the portable tests and checks stored experiment analyses. `Regression quality` adds a separate library-only safety net. It does not replace the reference-platform or slow scientific tests.

| Check | When | Failure criterion |
| --- | --- | --- |
| Generated properties | ordinary CI and coverage | seeded mathematical, refinement, or gradient invariant fails |
| Coverage | PR, main push, manual | library statements < 95% or branches < 90% (separate denominators) |
| Differential | PR | a probe differs from the PR base SHA (`rtol=1e-8`, `atol=1e-10`), is nonfinite, or changes shape |
| Coarse performance | PR | median CPU step time exceeds `2.5 * base + 1 ms`, or peak process RSS exceeds `1.5 * base + 128 MiB` |
| Mutation smoke | weekly, manual | a curated mutant survives, a baseline fails, or an anchor/infrastructure fails |

Generated cases use six explicit seeds, nonuniform grids, six generating families, arbitrary coefficients, and heterogeneous layers. They compare values/first derivatives with the definition-level mpmath oracle, preserve values and derivatives across exact nested refinement, and exercise batch and gradient consistency. This is deterministic randomized property testing, not a Hypothesis search/shrinker. Expand `SEEDS` for a larger local sweep; retain a failing seed as a regression case.

## Local commands

From the repository root (Python and torch versions as in `pyproject.toml`):

```sh
pip install -e '.[dev]' 'coverage>=7.10,<8'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m coverage run --branch --source=src/minimal_kan -m pytest tests/library -q -m 'not slow and not reference_platform'
python -m coverage json -o coverage.json
python tools/regression_quality.py coverage coverage.json
```

Coverage is for the library only, not `bench/`. Optional external adapters may be skipped in the library-only job; the existing CI still installs the benchmark extra. No coverage exclusions were introduced.

For cross-revision comparison, choose the pre-refactoring commit explicitly:

```sh
git worktree add --detach ../kan-before <base-commit>
python tools/regression_quality.py compare ../kan-before/src --performance
python tools/regression_quality.py mutate
```

Both versions run the **same current probe** in isolated Python processes with the same installed dependencies and single-threaded CPU settings. Import paths are checked. Differential probes compare observable outputs across six basis families, quasi-interpolation, weighted fits, refinement, heterogeneous mathematical inputs and trainable-shape layer values and gradients; they are not exhaustive nor a substitute for public contract tests. A deliberate semantic/API change requires an explicitly reviewed probe update, not silently relaxed tolerances.

Performance checks use warm-up, seven batches of ten forward/backward steps for each of two grid sizes, and median-of-three subprocesses in alternating revision order. The wide bounds are intended to catch gross regressions on shared CI runners, not to establish a paper-quality speedup. RSS includes interpreter and PyTorch overhead and only measures the process peak. Use the dedicated scientific benchmarks on a controlled machine for fine-grained timing and tensor memory profiling. Performance mode requires Linux/macOS (`resource`).

Mutation smoke checks five representative bugs in temporary copies: partition of unity, derivative sign, sample weighting, edge coefficient indexing, and the SiLU second derivative. The corresponding test must first pass on unmodified code, then produce a failing test on the mutant. A collection error or missing anchor is not counted as a kill. This is **not** a full mutation score. Update source anchors after intentional refactoring; preserve the behavior each mutant challenges.

GitHub branch protection is configured separately: to enforce PR merging policy, require the `coverage` and `differential` checks in addition to ordinary CI. This PR adds workflows, not repository settings.
