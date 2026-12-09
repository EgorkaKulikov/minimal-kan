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

## Pre-refactoring audit

The full-dependency `CI / test` job now writes `portable-test-results` (JUnit XML and
branch-enabled benchmark coverage JSON) even on test failure. `tools/ci_test_audit.py`
requires at least the recorded number of passing cases in each protected regression module,
with no skips, failures, errors or duplicate testcase identities in those modules. The full
CI job installs the optional adapters, unlike the library-only coverage job. Pytest still
automatically discovers every test; add new regression modules to `REQUIRED` and review
intentional test renames/removals with their replacement coverage. This is a per-file count
floor, not a guarantee that every historical assertion is unchanged. Slow tests have their
own JUnit artifact; reference-platform tests remain outside ordinary CI.

Benchmark coverage is initially report-only. Measure it on the full CI environment before
choosing a blocking threshold. Local pre-audit measurements with Python 3.13 / CPU torch 2.10
were 80.73% statements and 71.69% branches for the benchmark package (186 files); that run
had two environment-related failures and eight skips, so it is not a full CI baseline.
The library-only 95% / 90% coverage gates remain unchanged. The weekly/manual mutation smoke
now includes six benchmark mutants in addition to five library mutants; every baseline
must execute without skips before a failing mutant can count as killed.

`tests/test_refactor_contract.py` preserves public exports (additions are allowed), selected
core call signatures, representative trainable coefficient/nodal checkpoint key/shape
layouts and a regression experiment's configuration/record/hash contract. It is not a
complete ABI or migration policy; changes to these observable contracts require an explicit
compatibility decision. `test_scaled_domain_invariants.py` adds 40 affine-covariance cases
for eight families across five physical scales, including first and second derivatives.
The existing definition-level mpmath tests, numerical differential probes and 29 stored
analysis checks remain in place. Full historical experiment retraining, GPU and exact
reference-platform resampling are separate from these portable checks.
