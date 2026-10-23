# Paths moved by the repository restructure (October 2026)

The repository was restructured on branch `restructure` from tag `pre-restructure-2026-10-23`
(commit aabe8b8): the code became the installable package `minimal_kan` (`pip install -e .`,
no `PYTHONPATH=src`), the experiments were grouped by paper, and drafts went to `archive/`.
Files were moved with `git mv` only (`git log --follow <new path>` shows the history).
PROVENANCE records and stored raw files keep the old paths in their text: they describe the
state at run time. Use this table to translate an old path into the new one.

## Modules

| old import | new import |
|---|---|
| `from minimal_spline_basis import ...` (and the other flat `src/*.py`: competing_bases, gate, generating_exp, generating_local, init_schemes, kan_layer, kan_model, lsq_fit, shape_derivative, shape_estimation, targets, training) | `from minimal_kan.core.<module> import ...` |
| `from baseline_kan import ...`, `from calendar_kan import ...` | `from minimal_kan.bench.<module> import ...` |
| `from grant_bench[.x] import ...` | `from minimal_kan.bench.grant_bench[.x] import ...` |
| `from kan2[.x] import ...` | `from minimal_kan.kan2[.x] import ...` |

## Whole trees (relative paths inside are unchanged)

| old | new | files |
|---|---|---|
| `experiments/grant_kan/` (whole tree except `scouts/`, `T-ML-4/`) | `experiments/paper-ml/` | 355 |
| `experiments/scripts/kan2/` (whole tree) | `experiments/kan2/scripts/` | 104 |
| `experiments/raw/kan2/` (whole tree) | `experiments/kan2/raw/` | 455 |
| `experiments/tables/kan2/` (whole tree) | `experiments/kan2/tables/` | 8 |
| `experiments/grant_kan/scouts/` (whole tree) | `archive/experiments/grant_kan/scouts/` | 162 |
| `experiments/grant_kan/T-ML-4/` (whole tree) | `archive/experiments/grant_kan/T-ML-4/` | 5 |
| `docs/kan2/plans/` (whole tree) | `archive/docs/kan2/plans/` | 27 |
| `docs/kan2/reports/` (whole tree) | `archive/docs/kan2/reports/` | 83 |
| `src/kan2/` (whole tree) | `src/minimal_kan/kan2/` | 16 |
| `src/grant_bench/` (whole tree) | `src/minimal_kan/bench/grant_bench/` | 21 |
| `experiments/rerun/` (whole tree) | `archive/experiments/rerun/` | 3 |
| `experiments/rerun-logs/` (whole tree) | `archive/experiments/rerun-logs/` | 49 |

## Every directory (old directory -> new directory, number of files)

Paper experiments E0, E4 (+E4b), E5, E5b, E8 (+E810), E12-E16 now live in
`experiments/paper-ml/<E>/{scripts,raw,tables,figures}`; their shared modules
(`common*.py`) in `experiments/paper-ml/common/`; E1-E3, E6, E7, E9-E11, the `*.superseded`
raw files and LaTeX compile scratch in `archive/experiments/`. The file-level list is in
`MOVES.tsv` of the restructure task.

| old directory | new directory | files |
|---|---|---|
| `docs/kan2/plans/` | `archive/docs/kan2/plans/` | 27 |
| `docs/kan2/reports/` | `archive/docs/kan2/reports/` | 42 |
| `docs/kan2/reports/eq1-parts/` | `archive/docs/kan2/reports/eq1-parts/` | 12 |
| `docs/kan2/reports/eq1-parts-v2/` | `archive/docs/kan2/reports/eq1-parts-v2/` | 13 |
| `docs/kan2/reports/es24-parts/` | `archive/docs/kan2/reports/es24-parts/` | 5 |
| `docs/kan2/reports/v2-parts/` | `archive/docs/kan2/reports/v2-parts/` | 4 |
| `docs/kan2/reports/v3-parts/` | `archive/docs/kan2/reports/v3-parts/` | 7 |
| `experiments/figures/` (part) | `archive/experiments/figures/` | 10 |
| `experiments/figures/` (part) | `experiments/paper-ml/E4/figures/` | 2 |
| `experiments/figures/` (part) | `experiments/paper-ml/E5/figures/` | 2 |
| `experiments/figures/` (part) | `experiments/paper-ml/E8/figures/` | 3 |
| `experiments/grant_kan/` | `experiments/paper-ml/` | 2 |
| `experiments/grant_kan/T-ML-10/raw/` | `experiments/paper-ml/T-ML-10/raw/` | 10 |
| `experiments/grant_kan/T-ML-10/scripts/` | `experiments/paper-ml/T-ML-10/scripts/` | 5 |
| `experiments/grant_kan/T-ML-11/` | `experiments/paper-ml/T-ML-11/` | 5 |
| `experiments/grant_kan/T-ML-11/diag/` | `experiments/paper-ml/T-ML-11/diag/` | 1 |
| `experiments/grant_kan/T-ML-11/patches/` | `experiments/paper-ml/T-ML-11/patches/` | 5 |
| `experiments/grant_kan/T-ML-11/raw/` | `experiments/paper-ml/T-ML-11/raw/` | 13 |
| `experiments/grant_kan/T-ML-11/tables/` | `experiments/paper-ml/T-ML-11/tables/` | 3 |
| `experiments/grant_kan/T-ML-12/` | `experiments/paper-ml/T-ML-12/` | 7 |
| `experiments/grant_kan/T-ML-12/raw/` | `experiments/paper-ml/T-ML-12/raw/` | 6 |
| `experiments/grant_kan/T-ML-12/raw/L/` | `experiments/paper-ml/T-ML-12/raw/L/` | 18 |
| `experiments/grant_kan/T-ML-12/raw/scout/` | `experiments/paper-ml/T-ML-12/raw/scout/` | 13 |
| `experiments/grant_kan/T-ML-12/raw/scout2/` | `experiments/paper-ml/T-ML-12/raw/scout2/` | 22 |
| `experiments/grant_kan/T-ML-12/scripts/` | `experiments/paper-ml/T-ML-12/scripts/` | 13 |
| `experiments/grant_kan/T-ML-12/tables/` | `experiments/paper-ml/T-ML-12/tables/` | 6 |
| `experiments/grant_kan/T-ML-12c/` | `experiments/paper-ml/T-ML-12c/` | 10 |
| `experiments/grant_kan/T-ML-12c/raw/` | `experiments/paper-ml/T-ML-12c/raw/` | 9 |
| `experiments/grant_kan/T-ML-12c/smoke-p4/` | `experiments/paper-ml/T-ML-12c/smoke-p4/` | 2 |
| `experiments/grant_kan/T-ML-12c/tables/` | `experiments/paper-ml/T-ML-12c/tables/` | 3 |
| `experiments/grant_kan/T-ML-13/` | `experiments/paper-ml/T-ML-13/` | 12 |
| `experiments/grant_kan/T-ML-13/raw/` | `experiments/paper-ml/T-ML-13/raw/` | 57 |
| `experiments/grant_kan/T-ML-13/tables/` | `experiments/paper-ml/T-ML-13/tables/` | 4 |
| `experiments/grant_kan/T-ML-3/` | `experiments/paper-ml/T-ML-3/` | 3 |
| `experiments/grant_kan/T-ML-3-rest/` | `experiments/paper-ml/T-ML-3-rest/` | 5 |
| `experiments/grant_kan/T-ML-3-rest/raw/` | `experiments/paper-ml/T-ML-3-rest/raw/` | 9 |
| `experiments/grant_kan/T-ML-3/raw/` | `experiments/paper-ml/T-ML-3/raw/` | 15 |
| `experiments/grant_kan/T-ML-3/raw/lbfgs-fix/` | `experiments/paper-ml/T-ML-3/raw/lbfgs-fix/` | 21 |
| `experiments/grant_kan/T-ML-3/raw/p6-pilot-L1-variant-a/` | `experiments/paper-ml/T-ML-3/raw/p6-pilot-L1-variant-a/` | 3 |
| `experiments/grant_kan/T-ML-4/` | `archive/experiments/grant_kan/T-ML-4/` | 1 |
| `experiments/grant_kan/T-ML-4/raw/` | `archive/experiments/grant_kan/T-ML-4/raw/` | 4 |
| `experiments/grant_kan/T-ML-6/` | `experiments/paper-ml/T-ML-6/` | 11 |
| `experiments/grant_kan/T-ML-6/figures/` | `experiments/paper-ml/T-ML-6/figures/` | 2 |
| `experiments/grant_kan/T-ML-6/raw/` | `experiments/paper-ml/T-ML-6/raw/` | 21 |
| `experiments/grant_kan/T-ML-6/raw/pilot-r3/` | `experiments/paper-ml/T-ML-6/raw/pilot-r3/` | 5 |
| `experiments/grant_kan/T-ML-6/tables/` | `experiments/paper-ml/T-ML-6/tables/` | 2 |
| `experiments/grant_kan/T-ML-8/` | `experiments/paper-ml/T-ML-8/` | 3 |
| `experiments/grant_kan/T-ML-8/raw/` | `experiments/paper-ml/T-ML-8/raw/` | 15 |
| `experiments/grant_kan/T-ML-8/raw/pilot-r1/` | `experiments/paper-ml/T-ML-8/raw/pilot-r1/` | 4 |
| `experiments/grant_kan/common/` | `experiments/paper-ml/common/` | 4 |
| `experiments/grant_kan/paper_gen/` | `experiments/paper-ml/paper_gen/` | 6 |
| `experiments/grant_kan/scouts/A2/` | `archive/experiments/grant_kan/scouts/A2/` | 6 |
| `experiments/grant_kan/scouts/A2/raw/` | `archive/experiments/grant_kan/scouts/A2/raw/` | 11 |
| `experiments/grant_kan/scouts/AB/` | `archive/experiments/grant_kan/scouts/AB/` | 12 |
| `experiments/grant_kan/scouts/AB/raw/` | `archive/experiments/grant_kan/scouts/AB/raw/` | 28 |
| `experiments/grant_kan/scouts/CE/` | `archive/experiments/grant_kan/scouts/CE/` | 11 |
| `experiments/grant_kan/scouts/CE/raw/` | `archive/experiments/grant_kan/scouts/CE/raw/` | 11 |
| `experiments/grant_kan/scouts/D2/` | `archive/experiments/grant_kan/scouts/D2/` | 13 |
| `experiments/grant_kan/scouts/D2/raw/` | `archive/experiments/grant_kan/scouts/D2/raw/` | 31 |
| `experiments/grant_kan/scouts/DG/` | `archive/experiments/grant_kan/scouts/DG/` | 10 |
| `experiments/grant_kan/scouts/Der/` | `archive/experiments/grant_kan/scouts/Der/` | 5 |
| `experiments/grant_kan/scouts/Der/raw/` | `archive/experiments/grant_kan/scouts/Der/raw/` | 2 |
| `experiments/grant_kan/scouts/L/` | `archive/experiments/grant_kan/scouts/L/` | 5 |
| `experiments/grant_kan/scouts/L/raw/` | `archive/experiments/grant_kan/scouts/L/raw/` | 3 |
| `experiments/grant_kan/scouts/L2/` | `archive/experiments/grant_kan/scouts/L2/` | 6 |
| `experiments/grant_kan/scouts/L2/raw/` | `archive/experiments/grant_kan/scouts/L2/raw/` | 3 |
| `experiments/grant_kan/scouts/LS/` | `archive/experiments/grant_kan/scouts/LS/` | 5 |
| `experiments/raw/` (part) | `archive/experiments/raw/` | 60 |
| `experiments/raw/` (part) | `experiments/paper-ml/E0/raw/` | 2 |
| `experiments/raw/` (part) | `experiments/paper-ml/E12/raw/` | 5 |
| `experiments/raw/` (part) | `experiments/paper-ml/E13/raw/` | 8 |
| `experiments/raw/` (part) | `experiments/paper-ml/E14/raw/` | 4 |
| `experiments/raw/` (part) | `experiments/paper-ml/E15/raw/` | 6 |
| `experiments/raw/` (part) | `experiments/paper-ml/E16/raw/` | 6 |
| `experiments/raw/` (part) | `experiments/paper-ml/E4/raw/` | 9 |
| `experiments/raw/` (part) | `experiments/paper-ml/E5/raw/` | 3 |
| `experiments/raw/` (part) | `experiments/paper-ml/E5b/raw/` | 4 |
| `experiments/raw/` (part) | `experiments/paper-ml/E8/raw/` | 6 |
| `experiments/raw/kan2/` | `experiments/kan2/raw/` | 349 |
| `experiments/raw/kan2/EC1-cache/` | `experiments/kan2/raw/EC1-cache/` | 90 |
| `experiments/raw/kan2/ec3-val/` | `experiments/kan2/raw/ec3-val/` | 2 |
| `experiments/raw/kan2/proofs/` | `experiments/kan2/raw/proofs/` | 14 |
| `experiments/raw/rerun2-E14-t1/` | `experiments/paper-ml/E14/raw/rerun2-E14-t1/` | 3 |
| `experiments/raw/rerun2-E14-tdef/` | `experiments/paper-ml/E14/raw/rerun2-E14-tdef/` | 3 |
| `experiments/rerun/` | `archive/experiments/rerun/` | 3 |
| `experiments/rerun-logs/` | `archive/experiments/rerun-logs/` | 49 |
| `experiments/rerun2/` | `archive/experiments/rerun2/` | 3 |
| `experiments/rerun2/logs/` (part) | `archive/experiments/rerun2/logs/` | 8 |
| `experiments/rerun2/logs/` (part) | `experiments/paper-ml/E13/raw/rerun2-logs/` | 4 |
| `experiments/rerun2/logs/` (part) | `experiments/paper-ml/E14/raw/rerun2-logs/` | 4 |
| `experiments/rerun2/logs/` (part) | `experiments/paper-ml/E15/raw/rerun2-logs/` | 2 |
| `experiments/rerun2/logs/` (part) | `experiments/paper-ml/E16/raw/rerun2-logs/` | 3 |
| `experiments/rerun2/logs/` (part) | `experiments/paper-ml/E5/raw/rerun2-logs/` | 1 |
| `experiments/rerun2/logs/` (part) | `experiments/paper-ml/E5b/raw/rerun2-logs/` | 1 |
| `experiments/rerun2/logs/` (part) | `experiments/paper-ml/E8/raw/rerun2-logs/` | 4 |
| `experiments/scripts/` (part) | `archive/experiments/scripts/` | 18 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E0/scripts/` | 1 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E12/scripts/` | 3 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E13/scripts/` | 2 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E14/scripts/` | 1 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E15/scripts/` | 2 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E16/scripts/` | 3 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E4/scripts/` | 6 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E5/scripts/` | 2 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E5b/scripts/` | 2 |
| `experiments/scripts/` (part) | `experiments/paper-ml/E8/scripts/` | 3 |
| `experiments/scripts/` (part) | `experiments/paper-ml/common/` | 4 |
| `experiments/scripts/kan2/` | `experiments/kan2/scripts/` | 88 |
| `experiments/scripts/kan2/proofs/` | `experiments/kan2/scripts/proofs/` | 16 |
| `experiments/tables/` (part) | `archive/experiments/tables/` | 38 |
| `experiments/tables/` (part) | `experiments/paper-ml/E0/tables/` | 3 |
| `experiments/tables/` (part) | `experiments/paper-ml/E12/tables/` | 3 |
| `experiments/tables/` (part) | `experiments/paper-ml/E13/tables/` | 1 |
| `experiments/tables/` (part) | `experiments/paper-ml/E14/tables/` | 1 |
| `experiments/tables/` (part) | `experiments/paper-ml/E15/tables/` | 4 |
| `experiments/tables/` (part) | `experiments/paper-ml/E16/tables/` | 3 |
| `experiments/tables/` (part) | `experiments/paper-ml/E4/tables/` | 5 |
| `experiments/tables/` (part) | `experiments/paper-ml/E5/tables/` | 3 |
| `experiments/tables/` (part) | `experiments/paper-ml/E8/tables/` | 3 |
| `experiments/tables/kan2/` | `experiments/kan2/tables/` | 8 |
| `src/` (part) | `docs/` | 1 |
| `src/` (part) | `src/minimal_kan/bench/` | 2 |
| `src/` (part) | `src/minimal_kan/core/` | 13 |
| `src/grant_bench/` | `src/minimal_kan/bench/grant_bench/` | 21 |
| `src/kan2/` | `src/minimal_kan/kan2/` | 16 |
| `tests/` | `archive/tests/` | 5 |

## Acceptance fix (2026-10-24)
T-ML-12 exploratory scouts moved to the archive (author's decision: scouts go to `archive/`):
- `experiments/paper-ml/T-ML-12/scripts/scout12.py`, `scout2_*` -> `archive/experiments/grant_kan/T-ML-12/scripts/`
- `experiments/paper-ml/T-ML-12/raw/scout/`, `raw/scout2/` -> `archive/experiments/grant_kan/T-ML-12/raw/`
(old path before the restructure: `experiments/grant_kan/T-ML-12/...`)
