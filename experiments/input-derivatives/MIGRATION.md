# Migration of T-ML-6 to the bench (phase 3, 2026-11-11)

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Code: suite `bench/src/minimal_kan_bench/suites/synthetic_tml/tml6.py` -- protocol `tml6` of the task
`synthetic-jobs` (job plans, part S, gate d/dt, part D worker, LSQ part, supp L = 2 ported from
`historical external manuscript source (not included)/T-ML-6/{run_tml6_deriv.py, run_tml6_supp.py, tml6_mpref.py}` and `historical external manuscript source (not included)/common/gk_*.py`) and
the analysis kind `tml6` (ported from `analyse_tml6.py`; supp summary from an internal historical source (not included)
`historical external manuscript results (not included)/T-ML-6-supp-summarise.py`). Derivatives in t: `minimal_kan.nn.KANLayer.derivative`
(explicit basis derivative) for minimal splines, autograd for the controls; derivatives in s:
`minimal_kan.fit.dbasis_dshape` (forward-mode AD of the kernel formulas) instead of the former `eq:ds-omega`
formula of `core.shape_derivative`. Old code is not imported by the new path. Records: 1962 = part S (1) + LSQ (1)
+ part D (1680) + supp (280), read in place via `task_params.legacy_raw`; plan ids and job dicts = stored (1962/1962).

## Stop rule of the published run (uncommitted edit, reproduced)
`full-meta.json` records commit `aeea296` with `dirty: true`; the run imported `run_tml6_deriv.py` as edited 8 min
before the start and committed 1.5 min after it as `06732b3` (`historical external manuscript source (not included)/T-ML-6/PROVENANCE.md`,
`PROVENANCE-full.diff`): `train_tol(..., metric="train")` -- stop at TRAINING RMSE <= 1e-12 and `epochs_to` on
training RMSE. The committed `aeea296` would have stopped on TEST RMSE. The port reproduces the behaviour of the
published run (`metric="train"` in `worker_full` and `worker_supp`; `config.yaml: stop.metric: train`), so no legacy
test-stop switch is needed. The supp run (commit `2b78e2f`, `PROVENANCE-supp.md`) used the same harness with
`metric="train"` explicitly. Confirmed on the stored rows: every resampled job has the stored `stopped_at`.

## Criterion 1 -- analysis of the stored raw rows: PASSED (exact)
`mkbench analyse T-ML-6` on the 1962 stored records:
- `results/analysis.json["analysis"]` equals the published `historical external manuscript source (not included)/T-ML-6/raw/analysis.json` with rtol = 0
  (`compare_json`: 0 differences);
- `results/tables/tab_tml6_H6b.tex`, `tab_tml6_H6c.tex` are byte-identical after the first line to
  `historical external manuscript source (not included)/T-ML-6/tables/`; `results/tables/supp-summary.md`: all 54 table rows identical to
  `historical external manuscript source (not included)/T-ML-6/raw/supp-summary.md` (header lines differ: source path / commit line dropped);
- `mkbench verify T-ML-6`: identical.

## Criterion 2 -- resample (40 of 1962 jobs + part S + LSQ part, ~15 min)
`mkbench resample input-derivatives --cells 40 --sample-seed 2026` (34 part-D jobs: every variant; 6 supp jobs),
plus the deterministic records re-computed directly (part S + gate 41 s, LSQ 2 s) and two supp control jobs.

**Part D (34 jobs) -- PASSED under rule (3b).** Chebyshev and cubic-B jobs (15) bitwise equal. Reported values
(`e_prime`, `rmse_test`, `rmse_train`) within 1e-6 in 33 of 34 jobs; the exception is `f_H|H|10|1` (target in the
space, H6(a) verification): e' 4.96782e-12 vs 4.96770e-12 (rel 2.5e-5; just above the 1e-12 threshold, noise
level, enters no test) and rmse 6.6e-13 (machine level, rule (3a)). Stop epochs equal in all 34. Secondary
late-trajectory fields beyond 1e-6 (listed, not compared, rule (3b)): `best_epoch` 23 jobs, `best_upto` 24,
`rmse_test_at_cap` 23, `rmse_test_final` 25, `rmse_train_final` 24 (counts over all 40 jobs).
**LSQ part (deterministic) -- PASSED.** 672 values: 596 above 1e-12, max rel 2.8e-10 (`f_EP|H|40` rmse_test);
76 values <= 1e-12 (in-space LSQ errors, rule (3a)) differ up to rel 0.74, so `noise_floor` 1.99e-14 -> 6.7e-15 and
the 16 `H6a.e_own_lsq` values (all < 2e-14) change; the protocol uses them only as "noise level".
**Part S + gate (deterministic, check of the implementation) -- same verdicts.** `S_pass`, `gate_pass` and all 48
per-row `pass` flags equal. The measured errors are rounding-level discrepancies of a different implementation
(forward-mode AD of the kernel formulas instead of the chain formula `eq:ds-omega`), compared by outcome (rule
(3a)): max formula vs mpmath 8.4e-12 -> 3.7e-12, autograd vs mpmath 1.1e-11 -> 4.4e-12, min central difference
8.6e-9 -> 2.2e-9 (bound 1e-8), gate d/dt <= 1.4e-15 -> <= 5.6e-15 (bound 1e-10). In `analysis.json` only
`max_formula_vs_mpmath` changes.
**Effect on the result** (40 records + part S + LSQ substituted, analysis re-run): H6(b) win 20/24, p = 1.5e-3;
H6(c) difference not established; `tab_tml6_H6b.tex`, `tab_tml6_H6c.tex` identical; every part-D median within
1e-6; 22 analysis numbers differ beyond 1e-5 -- 16 `H6a.e_own_lsq`, 5 `noise_floor*` (all < 2e-14) and
`max_formula_vs_mpmath`.

**Supp L = 2 (6 minimal-spline jobs) -- NOT MET; STOPPED for the author's decision.** The supp is descriptive
(no hypothesis), but its numbers are reported values of `supp-summary.md` / the supplementary of the paper.
All 6 resampled B/T/H/ET jobs differ in reported values far beyond 1e-5: e' rel 4e-5 (B n=10 s5) .. 0.67
(T n=20 s9: 0.0920 -> 0.0303), rmse_test up to 0.68. Substituted into the 280 records: 6 of 28 (variant, n) cells
of the summary change, e.g. T n=20 median e' 4.28e-2 -> 2.97e-2, ratio of medians e'_B / e'_T 3.09 -> 4.45,
seed pairs > 1 5 -> 6; ET n=40 ratio 1.044 -> 1.038.
Cause (verified, not adjusted): the former code is deterministic (`run_tml6_supp.worker` from HEAD on
`comp2d_harm|B|10|5` reproduces the stored row bitwise: e', rmse, best_epoch, final); Chebyshev and cubic-B supp
jobs (`cheb|5|3`, `cubicB|5|4`) are bitwise equal under the port. Minimal-spline training curves start equal to
rounding (first checkpoint rel <= 4e-13) and separate by > 1e-6 at epochs 550-3550: the L = 2 network clamps the
hidden values and its 20000-step Adam trajectory amplifies the rounding-level difference of the new basis
columns (as in T-ML-8, but here the reported minimum itself moves: L = 2 at n = 20, 40 is in the unstable regime,
seed spreads of 10^3-10^4 in `supp-summary.md`). Not a rank-deficient LSQ design (rule 3).

### Decision needed (author)
Accept T-ML-6 with: criterion 1 exact; part D and LSQ within the rules (3a)/(3b); part S with the same verdicts;
supp L = 2 reproduced only bitwise for the controls and qualitatively for minimal splines (descriptive, no verdict)
-- or require bit-level reproduction of the supp, which needs the former core chain formulas for the
minimal-spline columns.

## Not changed
`historical external manuscript source (not included)/T-ML-6/` (scripts, raw, PROVENANCE) is untouched (phase 5); raw rows stay in place.

## Supp L = 2: sensitivity check (2026-11-11)
Question: are the supp differences a defect of the port, or is the published value itself chaotic? The 6
resampled minimal-spline supp jobs were re-run with the FORMER code (HEAD copy of `run_tml6_supp.py` +
`experiments/paper-ml/common/gk_*.py` + `minimal_kan.core`, `torch.set_num_threads(1)`) in three modes:
- `stable=False`: classical T/H frames (1, sin, cos) / (1, sinh, cosh), as in the published run;
- `stable=False` + perturbation: after the seeded initialisation every parameter is multiplied by (1 + 2^-50),
  i.e. changed by a few units in the last place (the mathematics is unchanged);
- `stable=True`: well-conditioned local T/H frames of `core.generating_local` (same space, same basis up to rounding).
  This mode is defined only for T and H; B is polynomial and ET has no local frame.
Values are e' = max(e'_1, e'_2); relative difference to the stored value in brackets. Scripts and log:
`~/.veai/temp/mkarch/3/tml6/supp-check/` (`one.py`, `run.sh`, `results.jsonl`).

| job (comp2d_harm) | stored e' | former, stable=False | former, stable=False, init x (1+2^-50) | former, stable=True | new (bench) |
|---|---|---|---|---|---|
| B n=10 s5 | 0.00832223 | 0.00832223 (=) | 0.00841016 (1.0e-2) | -- (B: no frame) | 0.00832256 (4.0e-5) |
| B n=40 s3 | 60.6616 | 60.6616 (=) | 55.4724 (8.6e-2) | -- (B: no frame) | 54.1118 (1.1e-1) |
| T n=10 s10 | 0.0140742 | 0.0140742 (=) | 0.0140594 (1.0e-3) | 0.0136071 (3.3e-2) | 0.0136883 (2.7e-2) |
| T n=20 s9 | 0.0920112 | 0.0920112 (=) | 0.217814 (5.8e-1) | 0.0347181 (6.2e-1) | 0.0303157 (6.7e-1) |
| H n=40 s10 | 26.1329 | 26.1329 (=) | 26.3212 (7.2e-3) | 26.2389 (4.0e-3) | 26.372 (9.1e-3) |
| ET n=40 s8 | 42.4981 | 42.4981 (=) | 41.6441 (2.0e-2) | -- (ET: no frame) | 42.9884 (1.1e-2) |

Findings:
- The former code with `stable=False` reproduces all 6 stored values bitwise. The ported setup is therefore
  right; the difference comes only from rounding of the basis columns.
- A last-digit perturbation of the initial weights in the former code itself shifts e' by 1e-3 .. 0.58. That is
  the same order as the new code (4e-5 .. 0.67) and sometimes larger, in the opposite direction (T n=20 s9:
  0.092 -> 0.218 by perturbation, -> 0.030 new). For B, which has no `stable` switch and only polynomial columns,
  the perturbation alone gives 1e-2 and 8.6e-2.
- `stable=True` in the former code differs from the stored value as much as the new code does: T 3.3e-2 / 0.62,
  H 4.0e-3. It lands close to the new code (T n=20: 0.0347 vs 0.0303).
- Conclusion: **the published supp e' is a chaotic quantity**, not a defect of the port. The 10^4-step Adam
  trajectories of the L = 2 network amplify rounding-level differences to O(1e-2 .. 1) in the reported minimum.
  The descriptive supp cells (median and range over 10 seeds) are therefore known only to that resolution. Rule
  (3v)(a) holds: the former code with stable=False is exact, and stable=True differs as much or more. (b) fails
  for the supp only: 6 of 28 descriptive cells change, but the supp has no verdicts. Accepting the supp under
  these terms is the author's/supervisor's decision.

## Decision (2026-11-11): supp L = 2

Accepted as a descriptive supplement. The sensitivity check shows the published e' of supp L = 2 is chaotic: the old
code reproduces all six stored values bitwise, and multiplying the initial weights by (1+2^-50) in that same old code
moves e' by 1e-3...0.58 (also for B, which has no stable switch), the same order as the port (4e-5...0.67). Supp has
no verdicts; its cells are medians over 10 seeds determined only to O(1e-2...1). The port is correct; the stored
summary stays the reference record of the published run. Text consequence for the manuscript: supp L = 2 values
must not be quoted to more significant figures than this sensitivity supports.
