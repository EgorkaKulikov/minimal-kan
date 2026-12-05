# Migration of E4 to the bench (phase 3, 2026-11-11)

Status: **migrated** -- criterion 1 exact (five raw files at rtol 0, five tables byte-identical); criterion 2 on
all 321 cells: least squares and training within tolerance except (a) machine-level matched E0 (rule 3a),
(b) three configurations the former gate rejected only because of the plain T/H frames (rule 3v), (c) the two
n = 80 training cells of the two-regime part, trajectory sensitivity (rule 3g). No verdict, trend, tolerance window
or conclusion changes; printed table entries change only at machine level (rule 3a).

Code: new suite `bench/src/minimal_kan_bench/suites/training_e/` (later also E8, E14): task `shape-tolerance`
(`_e4_task.py`), targets `e347:{poly1d,harm1d,exp1d,mixed1d}` (`_e4_targets.py`: former `core.targets` normalised by
`common_e347.normalize_target`, bitwise equal), edge / gate / least squares / training helpers (`_e4_fit.py`:
`minimal_kan.basis` stable local frames, `minimal_kan.fit.lsq_fit_function`, training by
`minimal_kan_bench.training.train` with one check at the last epoch = final state), E4b initial functions
(`_e4_init.py`: g_0 poly / piecewise copied from `run_e4b_init.py`, projection by `minimal_kan.nn.init`), analysis
kind `shape-tolerance` (`e4_analysis.py`: derived quantities of the five former scripts) and tables
(`e4_tables.py`: formatting of `make_tables_figures.py`; tab:e4-two-regimes had no generator, its format is
reconstructed). Gate: construction checks of `minimal_kan.basis` (Wronskian, degenerate steps), finite values,
partition of unity <= 1e-11 on 40 n points (former Q1) and the chain denominator >= 1e-12 (former Q7,
gamma h = pi m). Old code (`core.*`, `common_e347.py`, E4 scripts) is not imported by the new path. Shared bench
files untouched. Figures are not regenerated.

Plan: 321 cells, one job each (seed 0; the three init seeds are inside a cell, as the former medians): scan 78,
boundary 13, L8 9, tolerance 126 (120 + 6 baselines), lower edge 11, two regimes 24, E4b 60. Stored records =
plan (test).

## Criterion 1 -- analysis of the stored cells: PASSED (exact)
`mkbench analyse E4` on the stored `historical external manuscript source (not included)/E4/raw/{e4-shape,e4-tolerance,e4-tolerance-lower,e4-two-regimes,
e4b-init}.json` (read in place, `task_params.legacy_raw`): `results/analysis.json` keys `shape`, `tolerance`,
`tolerance_lower`, `two_regimes`, `init` equal the five stored files on every key and value with rtol = 0 and no
ignored keys (0 differences: widths, tolerance summary, observed orders, contamination flags, E4b spreads). The
five tables `table-e4-{detune,width,tolerance,two-regimes}.tex`, `table-e4b-init.tex` are byte-identical to
`historical external manuscript source (not included)/E4/tables/` after the `% GENERATED` line. The summary reproduces the printed verdicts of the former
logs: tolerance [0.400, 1.350] for T and H at n = 10, 20, 40; E4b 'coef' vs 'function' best family equal on 4/4
targets; g_0 class trig / poly / piecewise 'stable' on 4/4.

## Criterion 2 -- resample of every cell
`mkbench resample E4 --cells 150 --steps 1 --sample-seed 2026 --atol 1e-12` (150 cells, ~13 min, one thread, on a
loaded machine) and the remaining 171 cells by the same `run_sweep` (`rest.py`): all 321 cells re-run, 0 errors.
Log, fresh records and the evaluation: `~/.veai/temp/mkarch/3/training_e/E4/{resample.log,resample.json,rest.jsonl,
eval.py,eval.log,eval.json}`.
- Least squares E0, 255 finite values in both: 235 above 1e-12 within rel 1.4e-9; 20 below 1e-12, compared by
  outcome (rule 3a, listed below).
- Training E1, 237 values: 235 within rel 1.7e-6 (rule 3b: 1e-5); **2 beyond** (two-regime part, n = 80, rule 3g).
- E4b medians `err`, 60: 59 within rel 9.3e-7; 1 below 1e-12 ((poly1d, B, g_0 poly) 4.31e-13, rel 2.1e-5, rule 3a).
  Projection residuals `resid`, 48 finite: within rel 1.9e-13.
- Gate outcome, 149 cells: 147 equal (pi and 2 pi rejected as before), **2 changed** plus one lower-edge cell (rule
  3v, below).
- Secondary fields not stored, not compared: per-seed `e1_seeds` / `errs` of fresh records, gate reasons (texts
  of the former Q1-Q7 differ from the new gate messages; the outcome is compared).
- E4b `spread` (max / min over the three seeds; in the raw file, not in any table or verdict): 57 within rel 4.7e-6,
  **3 beyond** -- H on exp1d, 'coef' 9503 -> 864, 'function' trig (blocks 1 and 3) 4.650 -> 4.673 (rule 3g, below).

### Machine-level E0 (rule 3a): 20 values
The matched diagonal, stored (plain frames) -> fresh: T on harm1d 1.03e-15 -> 4.28e-16 (n = 10), 9.11e-16 ->
8.63e-16 (20), 1.45e-15 -> 8.41e-16 (40), 4.63e-15 -> 1.05e-15 (80); H on exp1d 3.68e-16 -> 2.85e-16 (10),
7.47e-16 -> 4.77e-16 (20), 2.51e-15 -> 4.20e-16 (40), 1.01e-14 -> 5.85e-16 (80); each n = 10, 20, 40 value occurs in
the scan, tolerance and two-regime parts. Outcome unchanged: at the floor for every n (gains are floored at 1e-13,
so G(E0) and every tolerance / width are unchanged). The fresh values no longer grow with n (plain frames lose
~eps/(lambda h)^2, as in E0): observed orders of the matched E0 T [0.18, -0.67, -1.68] -> [-1.01, 0.04, -0.33],
H [-1.02, -1.75, -2.01] -> [-0.74, 0.18, -0.48] (claim "the matched error does not grow with n, it stays at the
floor" -- unchanged, if anything clearer).

### Gate outcome changed by the stable frames (rule 3v): 3 configurations
| cell | stored (plain) | fresh | former code, stable frames |
|---|---|---|---|
| T, gamma h = 0.001 (gamma = 0.01), n = 20, harm1d (boundary) | rejected: Q1 2.7e-10, Q2, Q4, Q6 | E0 2.6352e-4, E1 2.6474e-4 | gate passes, E0 2.6352e-4 (rel 5.7e-14) |
| T, multiplier 0.02 (gamma = 0.08), n = 20, harm1d (lower edge) | rejected: Q2 1.23e-12 > 1e-12 | E0 2.6342e-4 < E0(B) 2.6352e-4: better | gate passes, E0 rel 5.5e-14 |
| H, multiplier 2.0 (kappa = 6), n = 10, exp1d (scan, tolerance) | rejected: Q4 1.36e-11 > 1e-11 | E0 1.2374e-3, E1 1.2222e-3 | gate passes, E0 rel 3.0e-14 |

The former code with `stable=False` (as published) reproduces all three rejections; with `stable=True` the former
gate accepts them and its E0 equals the fresh one to 6e-14 (`probe_gate.py`, `old_e0.py`). Effect on the result:
widths, tolerance windows and all five tables unchanged (H at kappa = 6, n = 10 is worse than B: G(E1) = 0.34, not
in the tolerance; the detune table is n = 20 only); the boundary verdict "degenerate at gamma h in pi Z" unchanged
(pi and 2 pi rejected by the chain-denominator and Wronskian checks). Changed observations: the lower edge of the
tolerance (E0, n = 20) now includes 0.02 (G = 1.0004) -- the former "x0.02: gate reject" was a plain-frame
artefact; gamma h = 0.001 is not "computationally degenerate" in the stable frame.

### Trajectory sensitivity (rule 3g)
Former code in a git-archive copy (`core.training.train_model` / `run_e4b_init._train_no_reinit`, plain frames as
published), per seed (`cause.py`, `cause_reg.py`; logs `cause*.log`):

| quantity (median of seeds 1-3) | stored = former plain | former stable | former plain, weights x(1+2^-50) | new |
|---|---|---|---|---|
| two regimes, B on exp1d, n = 80, E1 | 4.592e-6 (seeds 4.59e-6, 1.01e-6, 5.24e-6) | -- (no switch) | 1.661e-6 (1.66e-6, 1.01e-6, 2.07e-6) | 1.210e-6 (1.63e-6, 1.01e-6, 1.21e-6) |
| two regimes, H on exp1d, n = 80, E1 | 2.591e-7 (2.59e-7, 6.63e-8, 2.69e-6) | 2.464e-6 | 5.427e-7 | 1.096e-6 |
| E4b H on exp1d 'coef', seed 2 (spread) | 8.758e-6 | 1.594e-5 | 1.686e-6 | 7.963e-7 |
| E4b H on exp1d 'function' trig, seed 2 | 4.288e-8 | 4.033e-8 | 4.814e-8 | 4.310e-8 |

The former code reproduces the stored values exactly; a 2^-50 perturbation of the initial weights moves them as
much as the port does. For B (no frame switch), seed 1, n = 80: old and new agree to 1.7e-16 after 100 epochs,
6.3e-15 (400), 6.9e-14 (1200), then 7.0e-6 (1600) and 0.65 (2000): rounding-level differences grow along the late
Adam trajectory near the error floor of the n = 80 edge. Effect: the n = 80 E1 values are in no table (tab:e4-two-
regimes prints E0 only); the contamination verdict at n = 80 is unchanged (E1/E0 = 2.6e6 -> 1.1e7 for H, and B is
not tested), as are all 8 flags; E4b medians (the table) are unchanged -- only the spread over seeds changes.

### Effect on the result (analysis and tables from all 321 fresh records)
- Verdicts: tolerance [0.400, 1.350] for T and H at n = 10, 20, 40 (all 6 unchanged; gains at exact matching and at
  +10 % equal to 4 digits, e.g. T n = 20: 3.150e4 and 4.738); widths of the minimum unchanged (all [1.00, 1.00]);
  two-regime law unchanged (observed orders of the baseline T 3.14 / 3.03 / 3.00, H 2.88 / 2.93 / 2.96 and of
  G(E0) identical; N2 gains identical); contamination 8 / 8 flags unchanged; E4b 'coef' vs 'function' best family
  equal on 4 / 4, g_0 class stable on 4 / 4; boundary: pi and 2 pi rejected.
- tab:e4-width, tab:e4-tolerance, tab:e4b-init: identical.
- tab:e4-detune: 2 entries differ, both machine level (rule 3a): matched E0 at n = 20, T 9.11e-16 -> 8.63e-16,
  H 7.47e-16 -> 4.77e-16.
- tab:e4-two-regimes: 8 entries differ, all in the column "E0 matched" at machine level (rule 3a), e.g. T n = 80
  4.63e-15 -> 1.05e-15, H n = 80 1.01e-14 -> 5.85e-16; G(E0) (floored at 1e-13) and the baseline column identical.
- Summary lines that change: boundary rejections [0.001, pi, 2 pi] -> [pi, 2 pi]; lower edge (E0, n = 20) T better
  than B for multipliers 0.05 ... 0.5 -> 0.02 ... 0.5; two-regime H n = 80 E1/E0 2.6e6 -> 1.1e7 (still contaminated).

## Criterion 3 -- rank-deficient designs: none
One edge, n + 2 columns on 4001 points; the designs are full rank for every admitted configuration (cond2 not
stored by the former code; the gate excludes gamma h in pi Z where the computed basis is arbitrary).

## Text consequences
- Precision of citation (rule 3g): E1 of the two-regime part at n = 80 (not printed in tab:e4-two-regimes; quoted
  only as "E1 grows while E0 stays at the floor") is reproducible only in order of magnitude (1e-6 vs 4.6e-6 for B,
  1.1e-6 vs 2.6e-7 for H); do not quote these values beyond one significant figure. The E4b spread over seeds of H
  on exp1d is not reproducible (9.5e3 vs 8.6e2); medians in tab:e4b-init are.
- Machine-level entries of tab:e4-detune and tab:e4-two-regimes (matched E0 ~1e-15) are noise of the former plain
  frames; cite them as "machine level" / "<= 1e-14", not as values, and not as growing with n.
- Lower edge of the tolerance window (Supplementary sup:mech-detune, "the gain exceeds one for 0.05 <= m <= 1.35";
  former note "x0.02: gate reject"): with the stable frames m = 0.02 is admissible and G = 1.0004 > 1; the printed
  statement and sup:tab-window (from E0 values reproduced to 1.4e-9) stay correct, but any statement that
  m = 0.02 is rejected by the gate, or that gamma h = 1e-3 is computationally degenerate (boundary scan), is an
  artefact of the plain frames.

## Not changed
`historical external manuscript source (not included)/E4/` (scripts, raw, tables, figures) and `historical external manuscript source (not included)/common/` are untouched; they go in phase 5.

## Decision
Accepted by verdicts under rules 3a (machine-level matched E0 and one E4b median at 4.3e-13), 3v (three gate outcomes
of the plain frames; former code with `stable=True` agrees with the port to 6e-14) and 3g (n = 80 E1 of the
two-regime part and the E4b spread of H on exp1d: former plain code reproduces the stored values exactly, a 2^-50
weight perturbation in the same code moves them comparably, and for B old / new diverge along the epochs
1.7e-16 -> 6.9e-14 -> 7.0e-6 -> 0.65). No verdict, trend or printed table value above machine level changes; the
published tables are those of the stored run and reproduce byte for byte (criterion 1).
