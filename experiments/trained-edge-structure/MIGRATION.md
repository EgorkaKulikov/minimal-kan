# Migration of T-ML-3 to the bench (phase 3, 2026-11-11)

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Code: suite `bench/src/minimal_kan_bench/suites/synthetic_tml/tml3.py` -- protocol `tml3` of the task
`synthetic-jobs` (network [2, w, 1] with a quadratic-B second layer, `train_p6` = Adam cosine + LBFGS, r3 edge
measure pi, E_floor M4, ladder plans, r3 pilot) ported from `historical external manuscript source (not included)/T-ML-3/{tml3_p6.py, run_tml3_edges.py}`
and `historical external manuscript source (not included)/common/gk_*.py`, and the analysis kind `tml3-ladder` ported from `analyse_ladder.py`. Minimal-spline
layers: `minimal_kan.nn.KANLayer`; controls: `minimal_kan.baselines.{structured_kan_layer, bspline_kan_layer}`;
old code is not imported by the new path. The protocol is shared with T-ML-3-rest (same setup, other targets:
`task_params.targets`, own `legacy_raw`), which is not ported here.

Records: 293 stored = floor (21) + L1-scaled (84) + L2-scaled (84) + L3-equiv (42) + L3-scaled (4 of 42 planned) +
L1-variant-a (44 of 84 planned) + r3-pilot (14); plan 371 nodes; every stored job is in the plan with the stored
job dict (293/293). Per-batch code versions reproduced: L1-variant-a -- init `random`, record keys before
`random-scaled`; L1-scaled -- LBFGS tolerances 1e-14 / 1e-16 (before the LBFGS-fix d1f74ea, no `lbfgs_iters`);
L2 / L3 -- zero tolerances; r3-pilot -- the r3 harness of 5e4e261 (n = 10, Adam 5000 + doubling, reported point =
LAST epoch, no stop rule; `epochs_to` on test RMSE is a diagnostic only, it selects nothing).

## Criterion 1 -- analysis of the stored raw rows: PASSED (exact)
`mkbench analyse T-ML-3` on the 293 records: `results/analysis.json["analysis"]` equals the published
`historical external manuscript source (not included)/T-ML-3/raw/ladder-analysis.json` byte for byte after `json.dumps` (compare_json rtol = 0: 0 differences):
0/3 targets admitted at L1, L2 and L3-equiv. `mkbench verify T-ML-3`: identical. `results/tables/ladder.md` and
`floor.md` are new renderings of that JSON / of `p6-floor.json` (the former script only printed them).

## Initial point and E_floor (deterministic)
- E_floor, all 21 rows recomputed: every value above 1e-12 within rel 5.5e-14; all 21 `excluded_from_admission`
  flags equal. Rule (3a): the in-space rows sep2d_harm3 x T and x cheb have E_floor ~1e-15 (stored 1.3e-15 /
  8.7e-16 .. 1.0e-15, new 5.3e-16 .. 9.4e-16; rel up to 0.62) -- machine level, compared by outcome (same flags).
- Initial point of all 128 L1 jobs (L1-scaled + L1-variant-a): `pi_init`, `n_significant_init`, `clip_train_init`
  bitwise equal; `rms_init`, `s_phi`, `sigma_phi` within rel 4.6e-16. The init draws use the stored generator order.

## Criterion 2 -- resample (10 of 293 records, ~8 min): verdicts equal; rule (3b) not met numerically
`mkbench resample trained-edge-structure --cells 10 --sample-seed 1 --rtol 1e-5` (log, JSON:
`~/.veai/temp/mkarch/3/tml3/resample.{log,json}`): 8 training jobs (B, EP, ET, H, T, cheb x 2, cubicB; L1-variant-a,
L1-scaled, L2-scaled, L3-equiv), one E_floor row, one r3-pilot job.
- r3-pilot `sep2d_harm3|2-2-1|cubicB|1`: bitwise equal. E_floor `sep2d_et|EP`: rel 5.5e-14.
- 8 training jobs: `learned` 8/8, `pi` 8/8 (all 0), `chosen_start` 8/8, `diverged` 8/8 equal. Reported values
  (rule 3b, 1e-5): rmse_test rel 9.4e-6 (B, variant a), 1.2e-5 (cheb, variant a), 2.2e-4 (H), 5.2e-4 (ET L3),
  1.5e-3 (T), 3.2e-3 (cubicB), 5.0e-3 (EP), 2.7e-2 (cheb L2); rmse_train 1e-8 .. 6.2e-3, cheb L2 0.16 (best of 3
  starts). The per-edge D_own / D_for / amp of these jobs move by 1e-4 .. 5e-3 (pi is unchanged).
- Secondary fields (not compared, rule 3b): `best_at` 3 jobs (by one LBFGS evaluation), `lbfgs_evals` 3,
  `rmse_train_adam_best` 4, `starts[*]` 19 values, `clip_train` 1 (cheb variant a, 3.4e-3).
- Effect on the result (the 10 records substituted, analysis re-run): admission unchanged at every stage (learned
  counts 0/1/7, 3/2/16, 3/0/7; 0/3 admitted); 12 cell medians of `ladder-analysis.json` change by 1e-7 .. 0.17
  (rel); `ladder.md` changes in 4 printed medians at the 3rd digit; `floor.md` identical.

## Sensitivity check of the reported RMSE (former code, 2026-11-11)
Question: are the resample differences a defect of the port, or is the published training RMSE itself chaotic?
Four of the resampled jobs were re-run with the FORMER code (HEAD copy of `tml3_p6.py` + `historical external manuscript source (not included)/common/gk_*.py`
+ `minimal_kan.core`, `torch.set_num_threads(1)`; L1-scaled with the pre-fix LBFGS tolerances) in the modes
`stable=False` (classical T/H frames, as published), `stable=False` with every initial parameter multiplied by
(1 + 2^-50) (a last-digit change, same mathematics), `stable=True` (local T/H frames; T only) and the port with the
same perturbation. Values: rmse_test, relative difference to the stored value in brackets. Scripts and output:
`~/.veai/temp/mkarch/3/tml3/{old_one.py, sens1.sh, sens2.sh, sens1.jsonl, sens2.jsonl}`.

| job | stored | former, stable=False | former, init x (1+2^-50) | former, stable=True | port | port, init x (1+2^-50) |
|---|---|---|---|---|---|---|
| L1-variant-a sep2d_harm3 2-5-1 B s1 | 0.301337 | 0.301337 (=) | 0.301332 (1.6e-5) | -- (B: no frame) | 0.301334 (9.4e-6) | 0.301324 (4.2e-5) |
| L1-scaled sep2d_et 2-5-1 EP s1 | 0.0239932 | 0.0239932 (=) | 0.0241396 (6.1e-3) | -- (EP: no frame) | 0.0241130 (5.0e-3) | 0.0237517 (1.0e-2) |
| L1-scaled sep2d_harm3 2-5-1 T s1 | 0.450271 | 0.450271 (=) | 0.450571 (6.6e-4) | 0.449132 (2.5e-3) | 0.449590 (1.5e-3) | -- |
| L2-scaled sep2d_et 2-5-1 cheb s1 | 0.0846801 | 0.0846801 (=) | 0.152569 (0.44) | -- (cheb: no frame) | 0.0870660 (2.7e-2) | -- |

Findings:
- The former code reproduces all four stored rows bitwise (rmse_test, rmse_train, learned, chosen start). The
  ported setup (init draws, schedule, LBFGS tolerances per batch, selection of the start) is therefore right; the
  difference comes only from rounding of the basis columns (minimal-spline kernels of `minimal_kan.basis`, the
  Chebyshev / cubic-B bases of `minimal_kan.baselines`).
- A last-digit perturbation of the initial weights in the former code itself moves the reported rmse_test by
  1.6e-5 .. 0.44 -- the same order as the port (9.4e-6 .. 2.7e-2) or larger, for B, EP and Chebyshev, which have no
  `stable` switch. For T, `stable=True` in the former code differs from the stored value (2.5e-3) as much as the
  port (1.5e-3). The 20000-step Adam + LBFGS trajectories of the [2, w, 1] network of unlearned runs (all 8
  resampled training jobs are unlearned, RMSE_test 1e-3 .. 0.69) amplify rounding to O(1e-5 .. 1e-1).
- Conclusion: the published training RMSE of this pilot is a chaotic quantity at the 1e-5 level; rule (3v)(a)
  holds where it applies (T) and the same mechanism is shown for families without a frame switch. (b) holds:
  `learned`, `pi`, chosen start and admission (0/3 at every stage) are unchanged, `floor.md` is identical, and the
  printed `ladder.md` medians move only in the 3rd digit in 4 rows. No verdict changes, so the port is accepted
  under rules (3b)/(3v) with this record; the stored `ladder-analysis.json` stays the reference of the published
  pilot. Text consequence: the per-cell RMSE medians of the T-ML-3 pilot must not be quoted to more than two
  significant figures.

## Not changed
`historical external manuscript source (not included)/T-ML-3/` (scripts, raw) is untouched (phase 5); raw rows stay in place. T-ML-3-rest is not ported here
(separate task); it can use the protocol `tml3` with its own `targets` and `legacy_raw` (its `tml3_p6.py` and
`run_tml3_edges.py` are byte-identical to the pilot's, `historical external manuscript source (not included)/T-ML-3-rest/PROVENANCE.md`).
