# Legacy reference implementations (tests only)

`mk_legacy/` holds verbatim copies of the former modules that were turned into thin wrappers in
phase 1b-4 (kan2 layers/edge specs/competitors, core.competing_bases, bench.baseline_kan,
grant_bench edges_own/sparse_bspline/edges_ext/local_fused). The parity tests in
`tests/library/{nn,baselines}` compare the new implementation with these copies.
Test files add this directory to `sys.path` (see `_legacy.py` next to them).
