# Migration of T-ML-6 to the bench (phase 3, 2026-11-11)

Code: suite `bench/src/minimal_kan_bench/suites/synthetic_tml/tml6.py` -- protocol `tml6` of the task
`synthetic-jobs` (job plans, part S, gate d/dt, part D worker, LSQ part, supp L = 2 ported from
`../paper-ml/T-ML-6/{run_tml6_deriv.py, run_tml6_supp.py, tml6_mpref.py}` and `../paper-ml/common/gk_*.py`) and
the analysis kind `tml6` (ported from `analyse_tml6.py`; supp summary from Scientific Agents
`papers/grant-kan/paper-ml/results/T-ML-6-supp-summarise.py`). Derivatives in t: `minimal_kan.nn.KANLayer.derivative`
(explicit basis derivative) for minimal splines, autograd for the controls; derivatives in s:
`minimal_kan.fit.dbasis_dshape` (forward-mode AD of the kernel formulas) instead of the former `eq:ds-omega`
formula of `core.shape_derivative`. Old code is not imported by the new path. Records: 1962 = part S (1) + LSQ (1)
+ part D (1680) + supp (280), read in place via `task_params.legacy_raw`; plan ids and job dicts = stored (1962/1962).

## Stop rule of the published run (uncommitted edit, reproduced)
`full-meta.json` records commit `aeea296` with `dirty: true`; the run imported `run_tml6_deriv.py` as edited 8 min
before the start and committed 1.5 min after it as `06732b3` (`../paper-ml/T-ML-6/PROVENANCE.md`,
`PROVENANCE-full.diff`): `train_tol(..., metric="train")` -- stop at TRAINING RMSE <= 1e-12 and `epochs_to` on
training RMSE. The committed `aeea296` would have stopped on TEST RMSE. The port reproduces the behaviour of the
published run (`metric="train"` in `worker_full` and `worker_supp`; `config.yaml: stop.metric: train`), so no legacy
test-stop switch is needed. The supp run (commit `2b78e2f`, `PROVENANCE-supp.md`) used the same harness with
`metric="train"` explicitly. Confirmed on the stored rows: every resampled job has the stored `stopped_at`.

## Criterion 1 -- analysis of the stored raw rows: PASSED (exact)
`mkbench analyse T-ML-6` on the 1962 stored records:
- `results/analysis.json["analysis"]` equals the published `../paper-ml/T-ML-6/raw/analysis.json` with rtol = 0
  (`compare_json`: 0 differences);
- `results/tables/tab_tml6_H6b.tex`, `tab_tml6_H6c.tex` are byte-identical after the first line to
  `../paper-ml/T-ML-6/tables/`; `results/tables/supp-summary.md`: all 54 table rows identical to
  `../paper-ml/T-ML-6/raw/supp-summary.md` (header lines differ: source path / commit line dropped);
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
`../paper-ml/T-ML-6/` (scripts, raw, PROVENANCE) is untouched (phase 5); raw rows stay in place.
