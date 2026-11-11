# Migration of ES3 -> experiments/ode-closed-form

Former source: `experiments/kan2/scripts/run_es3.py`, `es_common.py`, `es_exact.py`, `make_tables_es.py`,
`summarize_es.py`, `summarize_es_r4.py`; raw `experiments/kan2/raw/{ES3-odes.json}` (read in place, `task_params.legacy_raw`).

## Criterion 1: analysis of the stored raw data
`mkbench analyse` on the stored 184 cells: tables ES3-odes.md byte-identical to `experiments/kan2/tables`
(`compare_tables` = []). Verdict reproduced: H-ES3.1: not refuted -- a/H max E 5.34e-14, b/ET 1.55e-14, c/T3 1.87e-14, n(E>=1e-13)=0 (as raw/ES-summary.txt).

## Criterion 2: resample
Full recompute (all 184 cells, not a sample; ~17 s for ES1+ES3 together, one process) with the new code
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

## Следствия для рукописи new-kan2
Нет: числа и вердикты tab:S-bl-outcome, tab:S-bl-fail, tab:S-ode-gen и строк 1-2 tab:A-runs воспроизведены точно
(анализ побайтно, пересчёт без расхождений). Правка рукописи не требуется; при фазе 5 сменится только путь
к данным (experiments/ode-closed-form вместо experiments/kan2).
