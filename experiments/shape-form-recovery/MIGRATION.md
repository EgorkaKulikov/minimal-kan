# Migration of ES2 + ES4 + A-37 xcheck -> experiments/shape-form-recovery

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Former source (experiments/kan2/scripts): `run_es2.py`, `run_es4.py`, `es24_common.py`, `es4_lib.py`, `es2_stlsq.py`,
`stlsq_dict.py`, `stlsq_select.py`, `search_theta.py`, `summarize_es24.py`, `es24_boundary_stats.py`,
`es24_extra_stats.py`, `check_es24_integrity.py`, `xcheck_vika.py`, `xcheck_vika_p2.py`; batch `rerun_es24.sh`.
Raw read in place (`task_params.legacy_es2/legacy_es4/legacy_xcheck`): `experiments/kan2/raw/ES2-*.json` (14 files,
1260 runs), `ES4-{f1,f2,ET}.json` (9 configs), `xcheck-vika.txt` (72 scans + sanity line).
New code: suite `minimal_kan_bench.suites.shape_e` on `minimal_kan.basis` / `minimal_kan.fit.lsq`, ODE helpers
reused from suite `ode_e` (`_common`, `_cell.solve`, `_exact`); own STLSQ in `shape_e/_stlsq.py` (not pysindy).

## Criterion 1: analysis of the stored raw data
`mkbench analyse` reproduces byte for byte `ES24-summary-A22.txt` (reference summary), `ES24-boundary-A22.txt`,
`ES24-extra-A22.txt`; `xcheck-vika.txt` identical line by line after removing the per-line wall-time suffix ` t=…s`.
The integrity block of analysis.json replaces `check_es24_integrity.py` (1260 records, 180 per target, 60 STLSQ
cells per target, duplicates 0, NaN/Inf 0, status errors 0; ES4 modes 7/0/0, 7/10/20, 13/10/20 as stored).
Verdicts reproduced: H-ES2 s2b REF, dir REF; STLSQ grid-coarse vs dir {'LOSS': 3, 'WIN': 13, 'n/a': 11, 'PARITY': 15}
-> REF, oracle no verdict; H-ES4 (i) True (12 slopes 0.984..1.016), (ii) 8/20, (iii) 3/4, (iv) False.

Plain summary `ES24-summary.txt` (pre-A21 search, pre-A22 STLSQ): NOT reproduced -- its raw (former single files
ES2-{ET,EP,TE}.json of the first run) is not in the repository (only the A-21/A-22 rerun is stored; git history
has no other ES2 raw). The card names A-22 as the reference; the plain summary belongs to the withdrawn
pre-A21 report `results-ES2-ES4.pre-A21.md`. The old `summarize_es24.py` on the stored raw also outputs the A-22
text, not the plain one (checked in a copy of the tree). Difference A-22 vs plain = the rerun, not the summarizer.

## Criterion 2: resample
Environment as the stored stamp: macOS 15.5 arm64, torch 2.13.0, numpy 2.5.2, 2 BLAS/torch threads.
- Full recompute of two whole parts + all ES4 + all xcheck (322 jobs, 614 s, one process): `ES2-TE-t1` (180 runs,
  incl. STLSQ), `ES2-EP-t0b` (60 runs, K=1000, incl. STLSQ), ES4 f1/f2/ET (9 configs: mode1/2/3, neg control),
  xcheck A+B (73 lines). Every field equal to the stored one: max rel diff 0.0, 0 differences, 0 unmatched.
- `mkbench resample --cells 60 --sample-seed 7 --atol 1e-12`: 60 random cells (39 ES2 over EP/ET/TE, 2 ES4,
  19 xcheck): max rel diff 0, 0 beyond rtol, 0 unmatched.
- Earlier spot checks (ES2 ET-t0a, EP-t0a cells with STLSQ): exact.
No λ̂ switches occurred on the reference platform; the λ search (A-21 log-grid + Nelder-Mead / bounded scalar)
is ported verbatim. Off-platform the selection near flat minima may flip (J ~1e-30 in xcheck/neg control):
`test_quick_resample_matches` carries the `reference_platform` marker and is deselected in CI.
The sensitivity check (rule 3g) was not needed: no reported quantity differs.

## Rules applied
- 3a: 9674 ES2 and 184 ES4 float values are 0 or below 1e-12 (e.g. e_th, E_test at sigma=0, J of the negative
  control ~1e-30); compared by outcome (all identical anyway in the recomputed parts).
- 3: no rank-deficient cell needed a separate comparison (smin_A, cond recomputed exactly).
- TE NaN fix (`ES2-TE-nan-diag.txt`, `ES2-TE-nanfix-summary-diff.txt`): the port uses the fixed path only (joint
  global-frame system with e^{-lam o_k}, no e^{+lam o_k}); stored TE raw is post-fix, recompute of `ES2-TE-t1` exact.
- Stable T/H frames (rule 3v) not involved: ES2/ES4 use TExp / ExpPair / ExpTrig only.

## Decision
Migrated.

## Consequences for the new-kan2 manuscript
None: sec5 `tab:S-recovery` (304/308, 40/45, 21/23, 7/8 of 315), the method comparison text (parity 25, loss 8,
n/a 9 of 42), search-range boundaries (96, 114, 181 of 420), detuning (2 problems, 6 δ), residual-based estimation (36), and
rows 3–5 of `tab:A-runs` rely on A-22 texts reproduced byte for byte; recomputation without discrepancies.
Phase 5 changes only the data path (experiments/shape-form-recovery instead of experiments/kan2).
