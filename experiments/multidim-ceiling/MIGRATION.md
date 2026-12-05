# Migration of E5 to the bench (phase 3, 2026-11-11)

Status: **stopped for the author's decision** -- criterion 1 exact, criterion 2 within tolerance except one
training run (rel 2.2e-4 > 1e-5, cause verified below); verdicts and published tables unchanged.

Code: suite `bench/src/minimal_kan_bench/suites/approx_e/` (shared with E0): targets `e:<former name>` with the
'e56' normalisation of `common_e56.NormalizedTarget` (structure and match level from the former `core.targets`),
task `md-ceiling` (`_md_task.py`), fits and training (`_md_fit.py`: L = 1 joint least squares as the former
`joint_lsq_L1`; models on `minimal_kan.nn.KAN` with coefficient init N(0, 0.1^2) in edge order and
`minimal_kan.baselines.bspline_kan`; the former `run_training` loop), analysis kind `md-ceiling`
(`md_analysis.py`, parts 1-5 of `run_e5_multidim.py`) and tables E5-1/E5-2 (`md_tables.py`). Gate: as in E0.
Old code (`core.*`, `common_e56.py`) is not imported by the new path. The former parts that write no table
(part 5 spread, part 4 verdicts) are in `analysis.json` (`spread`, `separation`).

## Criterion 1 -- analysis of the stored cells: PASSED (exact)
`mkbench analyse E5` on the stored `historical external manuscript source (not included)/E5/raw/E5-multidim.json` (48 ceiling cells, 180 training runs:
8 targets x 6 variants x 3 seeds at L = 1, 2 targets x 6 x 3 at L = 2, read in place): `analysis.json`
`results` equals the stored JSON on every key and value with rtol = 0 (0 differences, same target order); both
tables are byte-identical to `historical external manuscript source (not included)/E5/tables/` after the `% GENERATED` line. Part 4 verdicts equal the
stored `E5-multidim.txt`: add2d_harm divergence -> optimisation, add4d_harm approximation, the other five no gain.

## Criterion 2 -- resample of every cell
`mkbench resample E5 --cells 1000 --steps 3 --sample-seed 2026 --atol 1e-12` (all 228 records, ~8 min, one
thread; log and fresh records in `~/.veai/temp/mkarch/3/approx_e/E5-resample-all.{log,json}`):
- Ceiling, 48 cells: above 1e-12 max rel 3.8e-13. Below 1e-12 (machine level, compared by outcome): (add2d_poly,
  B) 1.25e-15 -> 1.28e-15, (add2d_harm, T4*) 1.84e-15 -> 1.91e-15, (add4d_harm, T4*) 1.26e-15 -> 9.1e-16,
  (add2d_poly, cubic) 1.98e-15 -> 1.98e-15. The tables E5-1/E5-2 from the fresh cells differ only in these three
  machine-level entries (e.g. 1.84e-15 -> 1.91e-15).
- Training, 180 runs (reported value: best test RMSE): 176 within rel 1e-5 (max 9.9e-6; 5 between 1e-6 and
  1e-5, all at L = 2); 3 below 1e-12 (add4d_harm x T4*, L = 1, seeds 1-3: 4.9e-13, 1.5e-13,
  9.7e-14, fresh within rel 6e-5) -- compared by outcome; **1 beyond rel 1e-5: add2d_mixed x T4*, L = 1, seed 2:
  1.136727e-3 -> 1.136482e-3 (rel 2.2e-4).**
- Effect on the result: G(ceiling) and G(training) of the separation part within rel 1e-6 except add4d_harm
  G(training) 8.211047e9 -> 8.211054e9 (rel 8.5e-7, ratio of machine-level values); all seven verdicts unchanged;
  the add2d_mixed run is in no table and no verdict (add2d_mixed has no matched space). Seed spread: the only
  change > 1e-5 is add4d_harm T4* max/min 5.0631 -> 5.0628 (machine-level values).
- Late-trajectory fields: the stored file has none; fresh `best_epoch`, `linf`, `n_params`, `cond` are not
  compared (`resample_ignore`).

### Cause of the one training divergence (verified, not adjusted)
The published run used the former core basis in the plain T/H frames (`make_generating(stable=False)`, before
the stable frames became the default). Re-running the former `common_e56.run_training` with `stable=False`
reproduces all three stored add2d_mixed x T4* seeds exactly (1.1381998145438919e-3, 1.136727061980144e-3,
1.1395964963020486e-3); with the stable frames the former code gives 1.1395248e-3 for seed 2 (rel 2.5e-3 from the
stored value), the new path 1.1364824e-3. Seeds 1 and 3 agree to 1e-14 in all three variants. Seed 2 is a long
Adam plateau whose test-RMSE minimum is reached late (fresh best epoch 1150 of 1200), so rounding-level
differences of the basis (~1e-15) shift the reported minimum by ~1e-4 relative. Same mechanism as T-ML-8
(ep-et-transfer), but here the value is a reported one (analysis.json `results.add2d_mixed.train_L=1`).

## Criterion 3 -- rank-deficient designs: all 48 ceiling cells
The L = 1 block design [W(x_1) | ... | W(x_d)] repeats the constant function in every block (partition of
unity), so it has rank d (n + 2) - (d - 1): cond2 = 2.4e15 ... 6.8e15 in every cell (min B x add2d_harm, max
cubic x add4d_harm). gelsd returns the minimum-norm solution; the residual is unique, and above 1e-12 every
ceiling still agrees within rel 3.8e-13, so the outcomes are compared at rel 1e-6 anyway.

## Not changed
`historical external manuscript source (not included)/E5/` (scripts, raw, tables, figures), `historical external manuscript source (not included)/common/` are untouched; they go in phase 5. E5b
and E6 (other blocks of `make_tables_figures_e56.py`) are not part of this port.

## Decision needed
Accept the add2d_mixed x T4*, seed-2 run (rel 2.2e-4, no table or verdict affected) as a late-trajectory
effect of the stable frames, or require another treatment.

## Decision (2026-11-11)

Accepted. A reported value beyond rel 1e-5 is admissible when all three hold: (a) the cause is shown to be the switch
to the stable T/H frames — the old code with `stable=False` reproduces the stored value exactly and with
`stable=True` diverges as much or more; (b) tables and verdicts are unchanged; (c) the case is listed here with numbers.
The one case in E5 (add2d_mixed x T(g=4), L=1, seed 2: 1.136727e-3 -> 1.136482e-3, rel 2.2e-4; old code with stable
frames rel 2.5e-3; late Adam plateau, best test RMSE at epoch 1150 of 1200) meets all three: it enters neither the
tables nor the verdicts (add2d_mixed has no matched space), all 7 verdicts are unchanged. E5 is migrated.
