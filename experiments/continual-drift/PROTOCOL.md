# continual-drift (former T-ML-13): continual learning on drifting inputs

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

This experiment was declared and frozen before its pilot and its full run under the ID **T-ML-13**. The binding
protocol is a chain of the author's working protocols (not published; written in Russian before the run); this page only points to them and quotes the hypotheses. Nothing here amends the protocol.

## Binding files (later amends earlier)
- `T-ML-13-continual-draft.md` -- first draft (kept unchanged);
- `T-ML-13-p2.md` -- protocol after the plan critique (hypotheses H1, H1-lok, H2; thresholds; rule 12);
- **`T-ML-13-p3.md`** -- amendment of p2 (scope N1, retain rule N2, minors 1-6, implementation notes) and the
  section "Pilot outcomes and amendments before the full run" (2026-10-22, before any hypothesis outcome):
  lambda grid 1e-3 ... 1e7 (11 values), buffer grid {50, 200, 500}, lr = 1e-2, stable T / H_{p,p} frames
  for minimal-spline edges (amendment b2, commit c777ff5);
- outcome rule: `README.md` of the protocols ("Outcome rule"), rules `rules/ml-experiment-rules.md` 1-21.

## Question (p2, "Question and mechanism")
Does a KAN on minimal splines keep earlier tasks when trained sequentially on drifting data -- without a buffer
of past data and without a regulariser -- and how much more accurate is it than the alternatives?

## Hypotheses (p2 "Hypotheses", quoted)
Comparison by ACC_log: Delta = ACC_log(competitor) - ACC_log(ms-naive) (> 0 favours us); r = 10^Delta.
Two-sided sign test over the hypothesis cells (sign of Delta of the median over seeds); equivalence -- median r
and its >= 95 % CI inside [0.8, 1.25]; otherwise "difference not established". Cells where both have R < 1e-13
on every task are verification cells and are excluded (rules 7, 20). alpha = 0.05.
- **H1 ("without memory").** ms-naive against each of Chebyshev-, Fourier-, RBF-, MLP-naive. 4 comparisons,
  Holm on 4.
- **H1-lok (secondary).** ms-naive against B2-naive and B3-naive. Holm on 2.
- **H2 ("against remedies") -- one intersection-union hypothesis.** In each cell the best competitor with a
  remedy is the one of the 8 variants {Chebyshev, Fourier, RBF, MLP} x {replay, EWC} with the smallest median
  ACC_log; H2: ms-naive better than this best competitor. Sign test over cells, no Holm.
- Rule 12 (p2 m1): if doubling the training steps (seeds 1-3) changes the sign of an H1 / H2 cell, the doubled
  budget becomes the main one. Retain wording only by rule N2 (p3); scope phrase of N1 in every wording.

## Design (p2 + p3, as run)
12 hypothesis cells (s(w), d(w) on one edge for w_low, w_mid, w_high; a1-a3 on [2,1] and [2,5,1]) and 7
descriptive cells (R, k, a4 x 2 networks, a1-a3 [2,1] with drift along one coordinate); four tasks with input
intervals (-1,-0.5), (-0.5,0), (0,0.5), (0.5,1); 800 / 200 / 2000 fit / validation / test points per task;
Adam + cosine schedule, 1500 steps per task, full batch, reporting point = minimum training loss;
selection of space / buffer / lambda on validation data only (seeds 1-3); main seeds 1-10; buffer 10 (1-D,
seeds 1-3, descriptive); doubled budget (15 hypothesis variants, seeds 1-3).

## Former code and data
`historical external manuscript source (not included)/T-ML-13/` (`t13core.py`, `t13select.py`, `t13run.py`, `t13stats.py`, `analyse_t13.py`,
`make_tables_t13.py`, `run_full.sh`; raw `raw/full_*.jsonl` + `full_*_state.json`, provenance
`PROVENANCE-full.*`). Port: suite `minimal_kan_bench.suites.continual_e` (task `continual`, analysis kind
`continual-t13`); see `MIGRATION.md`.
