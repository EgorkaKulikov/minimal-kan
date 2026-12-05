# Migration of E13 to the bench (phase 3, 2026-11-11)

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Code: suite `bench/src/minimal_kan_bench/suites/layers_e/` (shared with E12), modules `_e13.py` (targets, edges,
direct solve, training, linearity and base-term checks on `minimal_kan.{basis,nn}`: B = `Poly`, T = `LocalTrig`,
H_{k,k} = `LocalHyp`; layer = `minimal_kan.nn.KANLayer` / `KAN`), `_e13_task.py` (task `direct-vs-grad`: every
procedure run of the former scripts is a cell -- 18 direct, 135 training, 2 linearity, 3 base-term = 158 cells;
targets `e13:harm`, `e13:runge`), `_e13_analysis.py` (kind `direct-vs-grad`: former raw structures, speed-up at
1/5/10 %, criteria H-A...H-D), `_e13_tables.py` (tab:e13-direct). No shared bench file was changed. Old code
(`minimal_kan.core`) is imported only by the diagnosis scripts (outside the repository) and not by the new path.

Probe points of the H-C check: the former script drew them from the global torch generator after all main-run
models had drawn their initial coefficients; `_e13.stream_points` replays that stream position (seed 20240101,
120 draws of 2(n + 2) numbers), which gives the stored points exactly.

## Criterion 1 -- analysis of the stored units: PASSED (exact)
`mkbench analyse E13` on the stored raw (read in place, 158 units): `E13_direct` equals `E13-direct.json` and
`E13_matched` equals `E13-matched.json` with rtol = 0 (0 differences, timings included).
Table: the published `historical external manuscript source (not included)/E13/tables/table-e13-direct.tex` was made from the first run (commit c61f005;
the raw kept as `archive/experiments/raw/E13-*.json.c61f005.superseded`). On that raw the generated table is
byte-identical after the `% GENERATED` line. On the current raw (rerun2, db7b93e) every error cell is identical;
only the speed-up column differs (timings of another run: e.g. 149/87/253 -> 109/76/191; starred
5.6e4/3.4e4/1.8e4 -> 4.2e4/2.3e4/1.3e4) -- the known load dependence (rerun2-VALIDATION.md §4).
Speed-up ranges (current raw): 5 % 39.3-212.5, 1 % 66.8-212.5, 10 % 38.6-120.5 over 15 rows (= rerun2 validation);
c61f005 raw: 39.1-253.1 / 79.3-294.0 / 39.1-165.1. Verdicts on both raws: H-A, H-B, H-C, H-D supported.

## Criterion 2 -- resample: 130 of 158 cells (~22 min, two background processes)
Sample: all direct, linearity and base-term cells, all LBFGS cells, Adam with <= 1e4 epochs, and 5 Adam cells
with 3e4 / 6e4 epochs (T_8 n = 10, 40 at 6e4; B n = 40 at 6e4; T_4 n = 10 at 3e4; runge/T_4 n = 20 at 6e4).
Timings (`sec*`) are not compared. 130 compared, 0 errors, 0 node differences (family, label).

| block | cells | max rel (values >= 1e-12) | rule |
|---|---|---|---|
| direct | 18 | 6.9e-13 | (1) |
| linearity L = 1, 2 | 2 | 8.5e-13 (L = 2: ratio 0.62667, dev 63.212) | (1) |
| base term (H-D) | 3 | 3.8e-13 | (1) |
| LBFGS (1e2, 3e2, 1e3) | 51 | 1.2e-11 | (1) |
| Adam <= 3e3 epochs | 33 | 9.1e-10 | (1) |
| Adam >= 1e4 epochs | 23 | up to 1.0 (17 cells beyond 1e-6) | (3g), below |

Rule (3a), values below 1e-12 (compared by outcome): direct solve with the truly matched T_8, n = 10/20/40:
stored 1.07e-15 / 7.28e-16 / 8.49e-16, fresh 9.35e-16 / 7.97e-16 / 7.86e-16 (machine floor either way); L = 1
scale deviation 0 / 0.
Rule (3), rank-deficient designs (rank deficiency d - 1 by construction, minimum-norm gelsd): cond2 of all 15
main-run designs, stored 2.4e14 ... 5.9e15, fresh 5.0e15 ... 8.0e15 (stable frames move cond2 of the T_4 and
H_{3,3} designs, the solutions agree to 7e-13); outcome identical. Stored cond2 per row (n = 10/20/40):
T_4 5.90e15 / 3.18e15 / 9.12e14; H_{3,3} 3.02e15 / 9.53e14 / 2.37e14; B 5.67e15 / 5.18e15 / 5.05e15 (harm and
runge share the design).

### Adam >= 1e4 epochs: beyond the tolerance, explained by rule (3g) (trajectory sensitivity), not by (3v)
17 of 23 cells differ by 1.1e-6 ... 1.0 (e.g. B n = 40, 6e4: 8.17e-4 -> 1.97e-4; T_4 n = 40, 1e4: 1.48e-4 ->
2.73e-3; T_8 n = 10, 6e4: 3.79e-11 -> 1.63e-4; T_8 n = 40, 6e4: 5.50e-13 -> 8.59e-11). Diagnosis (scripts
`~/.veai/temp/mkarch/3/layers_e13/diag.py`): one 6e4-epoch Adam trajectory (the stored budgets are prefixes of one
deterministic trajectory) with (a) old core, classical frames (`stable=False`), (b) old core, stable frames,
(c) old core classical frames, initial coefficients x (1 + 2^-50), (d) new code; test RMSE at 1e3/3e3/1e4/3e4/6e4.
- (a) reproduces the stored values exactly in every case checked (B n = 40; T_4 n = 20, 40; T_8 n = 10).
- B n = 40 (no stable switch): (a) 1.974071e-4 / ... / 1.973958e-4 / 8.169090e-4 = stored; (c) ... / 2.463e-4 at
  6e4; (d) ... / 1.974090e-4. max|c_old - c_new|: 3e-17 (epoch 1), 1e-15 (3e3), 1e-8 (1e4), 1e-7 (3e4), 4e-4
  (6e4); old vs perturbed old: 3e-16, 3e-16, 2e-8, 1e-7, 3e-4 -- the same growth from rounding.
- T_4 n = 40: (a) = stored; (b) 1.4821e-4 at 1e4 ... 6e4; (c) 1.4839e-4 / 1.4812e-4 / 3.83e-4; (d) 2.73e-3 at
  1e4, 1.48e-4 at 3e4 / 6e4. T_4 n = 20: (c) and (d) both move the 1e4 / 6e4 values in the 4th digit.
- T_8 n = 10 (target in the space, loss near 1e-20): (a) 1.13e-8 / 1.24e-16 / 6.51e-10 / 4.69e-8 / 3.79e-11 =
  stored; (b) 1.13e-8 / 1.44e-16 / 1.26e-7 / 4.01e-10 / 9.08e-5; (c) 1.13e-8 / 1.32e-16 / 1.97e-9 / 3.21e-10 /
  4.84e-6; (d) 1.13e-8 / 1.21e-16 / 2.60e-10 / 3.91e-9 / 1.63e-4.
So a 2^-50 perturbation of the start in the OLD code moves the late Adam values as much as the port does, and the
family without a stable switch (B) shows old/new growing from 1e-17 with the epochs: rule (3g). Rule (3v) does
not apply (the cause is not the frames: B has none, and stable frames in the old code scatter the same way).

Effect on the outcome (analysis on the stored records with the 130 fresh error values substituted, stored
timings kept): verdicts H-A ... H-D unchanged; speed-up at 1 %, 5 %, 10 %: 0 of 45 values changed (the cheapest
run within the threshold is always an early or LBFGS run); H-B gap 5.770466e-4 -> 5.770466e-4. Table: the
speed-up column and all direct / LBFGS cells unchanged; three cells of the column "Adam, 6e4" change:
T_8 n = 10: 3.79e-11 -> 1.63e-4; T_8 n = 40: 5.50e-13 -> 8.59e-11; B n = 40: 8.17e-4 -> 1.97e-4 (the
direct-solve cells of T_8 are at the machine floor, rule (3a)). The changed cells are late-trajectory values of
Adam on a convex quadratic problem driven to (or near) zero loss, not a property of the method.
Decision (by the rule set of the brief, as instructed for this port): accepted under (3g) -- the change of three
table cells is shown to be rounding growth along the trajectory, verdicts and the speed-up column are unchanged.
The stored-raw analysis (criterion 1) remains the reference for `results/`.

Textual consequence: precision of citation. Not to be cited as reproducible numbers: the Adam values at >= 1e4
epochs (in particular "Adam 6e4 reaches 3.79e-11 / 2.80e-11 / 5.50e-13 for T_8", "the gap after 6e4 epochs is
four orders" and the ratios 3.54e4x ... 6.47e2x of E13-matched.txt) and "on B at n = 40 Adam after 6e4 epochs is
four times worse than the direct solve" (results-E13.md §2 -- a rounding effect: perturbed start 2.46e-4, new
code 1.97e-4). Robust wording: on the matched space no training run reaches the direct solve (machine floor
~1e-15) at any budget; late Adam values scatter over orders of magnitude between bitwise-equivalent runs. The ML
manuscript (sec6-r4-arch.tex, supp-body.tex) cites only the speed-up ranges (39-213 / 67-213 / 39-121), which are
timing-dependent and unaffected by this port; tab:e13-direct itself is not \input in the current manuscript.

## Not changed
`historical external manuscript source (not included)/E13/` (scripts, raw, table) untouched; raw read in place (`task_params.legacy_raw`).
