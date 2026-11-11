# Legacy reference implementations (tests only)

`mk_legacy/` holds verbatim copies of the former modules that were turned into thin wrappers in phase 1b-4.
The parity tests of `tests/library/{nn,baselines}` no longer read them: they compare with golden fixtures
(`tests/library/data/golden`, produced from these copies by `make_golden.py`).  The only remaining users are
the wrapper tests in `tests/library/legacy_wrappers`, which check the wrappers in core/kan2/bench; both
directories go together with those wrappers in phase 5 (S5).
