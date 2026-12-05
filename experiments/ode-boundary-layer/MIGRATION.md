# Migration of ES1 -> experiments/ode-boundary-layer

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Former source: `experiments/kan2/scripts/run_es1.py`, `es_common.py`, `es_exact.py`, `make_tables_es.py`,
`summarize_es.py`, `summarize_es_r4.py`; raw `experiments/kan2/raw/{ES1-bl-a.json, ES1-bl-b.json}` (read in place, `task_params.legacy_raw`).

## Criterion 1: analysis of the stored raw data
`mkbench analyse` on the stored 1248 cells: tables ES1-E.md, ES1-E0_layer.md, ES1-E_d1.md, ES1-E_layer.md, ES1-E_out.md, ES1-cond.md, ES1-hypothesis.md byte-identical to `experiments/kan2/tables`
(`compare_tables` = []). Verdict reproduced: H-ES1: REFUTED (as stored, tables/ES1-hypothesis.md); A-17 outcomes WIN(B fail) 44, WIN 31, LOSS 2, PARITY 1 (n = 78), as raw/ES-summary-r4.txt.

## Criterion 2: resample
Full recompute (all 1248 cells, not a sample; ~17 s for ES1+ES3 together, one process) with the new code
(`minimal_kan.basis`, `minimal_kan.fit.lsq`, `minimal_kan.baselines`): every numeric field equals the stored one
exactly (max rel diff 0 above 1e-12); status, rank, n_degen, exist_ok identical; no errors.
Rule 3a: 2542 field values (ES1+ES3) are below 1e-12 (machine-level E at exact representations, e.g. f1 on TE,
ES3 a/H, b/ET, c/T3); compared by outcome (all stay below the 1e-13 machine floor of the tables).

## Rules applied
- 3a: machine-level values listed above (outcomes identical).
- 3: rank-deficient cells are compared by outcome; none differed (cond fields recomputed exactly).
- EP(1/eps,2/eps) = ExpPair, H = Hyp(lam, lam) (p = q): unaffected by the phase-1a review of Hyp p != q; recompute exact.

## Decision
Migrated.

## Consequences for the new-kan2 manuscript
None: the numbers and verdicts of tab:S-bl-outcome, tab:S-bl-fail, tab:S-ode-gen, and rows 1-2 of tab:A-runs are reproduced exactly
(analysis byte-identical; recomputation without discrepancies). No manuscript correction is needed; phase 5 changes only the path
to the data (experiments/ode-boundary-layer instead of experiments/kan2).
