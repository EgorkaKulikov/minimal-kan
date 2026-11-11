# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

Fixes after the repository review of 2026-11-10.

### Removed
- Run logs and the author's working protocols from the repository (protocols are not published;
  experiment `PROTOCOL.md` files quote the decisive wording). Both remain in the history up to the tag
  `pre-arch-2026-11`.

### Packaging and release
- Runtime dependencies reduced to what the library imports (torch, numpy, scipy, mpmath) with lower
  bounds; the paper bench, the experiment scripts and development tools moved to the extras `bench`,
  `paper` and `dev`. The exact environment of the published runs is `requirements-paper.lock.txt`.
- The extra `tslib` no longer conflicts with the base dependencies.
- `requires-python` set to `>=3.12` (the reference numpy/scipy need it).
- Added `authors`, `minimal_kan.__version__`, `py.typed`, `CITATION.cff`, this changelog, a GitHub
  Actions workflow, a ruff configuration and a pre-commit hook.

## [1.0.0] - 2026-10-24

State after the repository restructure (commit 161e52f): installable package `minimal_kan` with the
subpackages `core`, `kan2` and `bench`; experiments under `experiments/`, closed explorations under
`archive/`; tests under `tests/{core,bench,kan2,experiments}`.
