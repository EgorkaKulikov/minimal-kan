# Migration of EQ1 -> experiments/qi-nodal-parametrisation

Former source: `experiments/kan2/scripts/{run_eq1.py, eq_common.py, eq1_reg.py, summarize_eq1.py, summarize_eq1_lib.py}`
on `minimal_kan.kan2` (qi, basis, generating Poly/Trig(2.0)); port: suite `qi_e` on `minimal_kan.basis` and
`minimal_kan.fit.qi`. Raw read in place: `experiments/kan2/raw/EQ1-{a-n5,a-n10,a-n20,a-rankdef,b,c-n5,c-n10,c-n20}.json`.

## Criterion 1: analysis of the stored raw data
`mkbench analyse` (kind `qi-nodal`) reproduces the former `experiments/kan2/raw/EQ1-summary.txt` **byte for byte**
(all lines: H-Q1 shares, H-Q2 sigma_max ratios and k_tol order, H-Q3 sign tests with p, part c, H-Q4, budget).
Records: a (rank N) 1034, a-rankdef 200, b 16320, c 726, as before.

## Criterion 2: resample
Port vs stored, rtol 1e-6, values below 1e-12 by outcome; sample seed 2026, 2 processes max, ~2 min.

| part | records | numbers beyond 1e-6 | max rel |
|---|---|---|---|
| a, n = 5, 10, rank G = N cells (random) | 150 | 0 | 0.0 |
| a-rankdef (A-19 rerun, random) | 60 | 0 | 0.0 |
| c, n = 10 (random) | 30 | 0 | 0.0 |
| b, n = 10, K = N/2, noise seeds 1, 2 (all solves + 108-control groups with GD to 200000 steps) | 2 groups | 0 | 0.0 |
| earlier probe: a n = 5/10 K = 2N sigma 0 mode A (all optimisers), c n = 5/10 | 60 + 58 | 0 | 0.0 |

The threshold counts after GD/Adam (k_tol, stop_reason, steps, dist <= 1e-6) coincide exactly in every resampled
run: the stop-by-distance risk of the card did not materialise (identical arithmetic: kan2 basis = minimal_kan.basis,
B and T2 at gamma h <= 0.8 are not affected by the stable T/H switch).
Structural only: fields `rank_G`, `ref_kind` are absent in the stored `EQ1-a-n*.json` records (added to the runner by
A-19 after these files were written) -> `resample_ignore`; 300 such missing-field entries, no numbers involved.

**Superseded records.** The rank G < N cells of part a — (B, 5, 14), (T2, 5, 14), (B, 10, 12), (T2, 10, 12) — exist
twice: in `EQ1-a-n5.json` / `EQ1-a-n10.json` (219 records, written before A-19: dist and the stop measured to
c_min) and in `EQ1-a-rankdef.json` (200 records, A-19: dist to the implicit limit c_R). The former summary uses only
the rankdef rerun (A = a-n* without these cells, AD = rankdef); the port does the same. Re-running the a-n5 records
with the current code gives the A-19 values (e.g. B theta gd_own f2: stored dist 0.136 / k_tol None vs 9.9e-11 /
692) — they are the superseded pre-A-19 numbers, not a port defect; they enter no table or verdict.

## Rules applied
- rule 3a: none needed (no difference below 1e-12 either);
- rules 3b/3v/3g: not needed — no reported quantity differs; sensitivity check not run;
- rule 3 (rank deficient): the four rank G < N cells are handled by A-19 in the former code itself (c_R), above.

## Decision
Migrated. Criterion 1 exact, criterion 2 exact on 300 runs + 2 part-b groups.

## Text consequence
None for new-kan2 sec7 (tab:Q-equiv, tab:Q-step, tab:Q-penalty, tab:Q-defect): numbers and verdicts unchanged.
