# Migration of E15 to the bench (phase 3, 2026-11-11)

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Status: **stopped for the author's decision** -- criterion 1 exact (both raw files at rtol 0, four tables
byte-identical); criterion 2 (re-computation of all 219 rows on `minimal_kan.basis`) changes **verdicts and three
of the four tables**: the working range is no longer bounded by the C^1 tolerance (upper bound 5.8 / 4.1 -> none
up to 12), and the indicators eps_PU and the C^1 jump fall to rounding level by construction. The cause is proven
(below) -- the bounds of the published run are properties of the arithmetic of the former `core` formulas, not of
the bases -- but rule 3v does not apply (tables and verdicts change), so by the brief the decision is the author's.

Code: suite `bench/src/minimal_kan_bench/suites/approx_e/` (shared with E0, E5, E5b, E16): task `basis-stability`
(`_bs_task.py`; one cell per row of a former block, targets `e15:<block>`, method `basis-stability` with
`frame: classical | local`), indicators `_bs_measure.py`, blocks `_bs_blocks.py` (former loops, order and grids
verbatim; mpmath control verbatim), analysis kind `basis-stability` (`bs_analysis.py`: rebuilds both former raw
payloads, derived rows den_min_spread and window_all_ok, summary of verdicts) and tables (`bs_tables.py`: the four
former writers copied verbatim, returning text). Suite `__init__.py`: 3 import lines, 1 registration line, 2 doc
lines. Metric `gram_cond` registered in the suite. Old code (`core.*`) is not imported by the new path. Shared
bench files untouched.

## Criterion 1 -- analysis of the stored rows: PASSED (exact)
`mkbench analyse E15` on the stored `historical external manuscript source (not included)/E15/raw/E15-stability.json` (families 25, scale_scan 70,
scale_invariance 20 + 4 derived, shift 12 + substitution 4, ranges 3, mp_control 4) and `E15-scale.json` (scale
21, thresholds 4, repro_far 20, pi window 21 + 12, dimensions 3), read in place: `analysis.json` `stability` and
`scale` equal the two files on every key and value with rtol = 0 (0 differences, same key order). Tables
`table-e15-{stability,shift,scale,range}.tex` are byte-identical to `historical external manuscript source (not included)/E15/tables/` after the
`% GENERATED` line. Plan (219 jobs) = stored records. The former run itself is reproducible: the rerun2 scripts
at commit 52f7a0e (git-archive copy) rewrite all four raw files and four tables byte for byte (cmp).

## Criterion 2 -- re-computation of every row
`mkbench resample E15 --cells 1000 --steps 3 --sample-seed 2026 --atol 1e-12` (all 219 rows, 0 unmatched,
~1 min; former fields `config`, `gate_repro`, `gate_reasons` not recomputed). Two frames
(`~/.veai/temp/mkarch/3/approx_e/E15/{resample-*.log,resample-*.json,eval_resample.py,eval_resample.log}`):
- `classical` (config default; T = (1, sin gt, cos gt), H = (1, sinh kt, cosh kt), the spaces AND frames of the
  published run): 154 rows identical (rtol 1e-6, atol 1e-12); 15 differ only below 1e-11 (rule 3a); 50 differ
  substantively: scale_scan 15, repro_far 9, pi_exact 8, shift 6, thresholds 4, scale 3, substitution 3, ranges 2.
  Conditioning (cond Gamma, cond A), den_min, chain_min, min_val, the mpmath control and the dimensions agree.
  Two T rows at gamma*h = 2pi are rank-deficient (new cond 1.6e17 / 3.0e16, former NaN: construction failed).
- `local` (library default LocalTrig / LocalHyp): additionally den_min / chain_min differ in every T/H row (they
  are frame-dependent diagnostics: the chain columns are expressed in another frame of the same space); 76
  identical, 138 substantive.

### Effect on the result (analysis and tables from the fresh rows, classical frame)
- tab:e15-scale: identical (Gram conditioning vs shape scale -- the main stability comparison stands).
- tab:e15-range: **changed** -- T 5.8 / 6.1 and H 4.1 / 4.7 at C^1 tolerance 1e-11 / 1e-10, limiting "derivative
  jump" -> no failure up to the end of the scan (12) at both tolerances, no limiting indicator.
- tab:e15-stability: **changed in the last two columns only** -- eps_PU 4.4e-16..1.8e-15 -> 1.1e-16 for B, T, H;
  eps_phi 4.4e-16..1.5e-15 -> 1.9e-16..2.2e-16; cond Gamma, cond A, delta_min, Delta_min unchanged.
- tab:e15-shift: **changed** -- "without shift" eps_phi 4.5e-13 / 4.9e-13 / 2.1e-11 / 2.0e-7 -> 1.8e-14 / 4.2e-14 /
  4.2e-12 / 5.9e-8 (kappa*h 0.05..0.5; the growth with kappa*h stays), eps_PU without shift 4.9e-13..2.7e-7 ->
  1e-16 (now identically at rounding); p != q block: max|omega_shift - omega| 0.0429 / 0.146 / 0.326 -> 0.0380 /
  0.0959 / 0.213 (still O(1): the shift is illegal at p != q, verdict unchanged) and the reproduction residual of
  the substituted basis 1.5e-15 / 3.0e-16 / 1.0e-16 -> 1.0e-3 / 4.2e-3 / 8.9e-3 (now detects the substitution).
- Verdicts: ranges T upper 5.8 -> 12, H upper 4.1 -> 12 (limiting C1 -> none), lower bound 0.01 -> 1e-6 for both;
  H nonnegativity bound 4.1 -> 12 (T stays 4.1); scale_scan 11 flips fail -> ok (T 6.0 at n = 40; H 4.5..10 at
  n = 10, 40), all formerly C1-limited; scale ok_H at shape 5.0 (n = 10, 40, 80) fail -> ok; exact pi at n = 20, 40,
  80 fail (C1 0.36 / 0.36 / 0.12) -> ok; 3.1416 at n = 80 fail -> ok; window near pi "all ok" unchanged; shift
  p != q "illegal" 3/3 unchanged.

### Cause (`cause.py`, `cause.log`, `old_stable_ranges.py/.log` in the same temp directory)
Error of omega'_j (relative max over 400 points, n = 40) against the 50-digit mpmath reference
`minimal_kan.basis.reference.basis_values`, and the C^1 jump:

| family, scale | former core plain | former core stable | new classical | new local | C^1 former / new |
|---|---|---|---|---|---|
| T 3.0 | 9.4e-14 | 9.4e-14 | 7.0e-14 | 7.0e-14 | 1.0e-13 / 1.1e-16 |
| T 5.9 | 9.4e-14 | 9.3e-14 | 9.3e-14 | 9.3e-14 | 1.1e-11 / 1.9e-16 |
| H 3.0 | 4.8e-13 | 7.0e-13 | 8.8e-15 | 9.0e-15 | 7.1e-13 / 5.6e-17 |
| H 4.2 | 2.4e-11 | 2.5e-11 | 1.1e-14 | 1.1e-14 | 2.8e-11 / 1.6e-16 |
| H 5.0 | 1.6e-10 | 3.0e-10 | 1.2e-14 | 1.2e-14 | 3.0e-10 / 1.7e-16 |
| H 8.0 | 2.1e-6 | 1.8e-6 | 1.8e-14 | 1.8e-14 | 1.8e-6 / 2.2e-16 |

1. The former `core` evaluates every omega_j by the chain formulas (d_j, a_j^N, inverses of L, M, R) with
   cancellation that grows like e^{kappa h}; the C^1 jump at the nodes is the difference of two such
   evaluations, so it measures this rounding (2.8e-11 at kappa*h = 4.2, 1.8e-6 at 8). `minimal_kan.basis`
   evaluates omega_k = K_L(u) c_k, omega_{k-2} = K_R(v) c'_k with kernels that have double zeros at the interval
   ends and omega_{k-1} = 1 - omega_k - omega_{k-2}: the partition of unity and C^1 continuity hold by
   construction (~1e-16), the error against mpmath stays ~1e-14 up to kappa*h = 8. The H upper bound of the former
   run (4.1) is where this rounding crosses 1e-11; it is not a property of the space.
2. T: the error of both is ~1e-13; the former C^1 jump 1.1e-11 at gamma*h = 5.9 (bound 5.8) is again the
   difference of two chain evaluations near the zero of sin(gamma h) at 2pi; at exact pi (n >= 20) the former
   chain gives a 0/0 coefficient and a C^1 jump 0.36 (the former ok = 0 there), the kernel form has no 0/0.
3. The former switch `stable` (rule 3v test): former code with `stable=False` reproduces the stored files exactly
   (0 differences); with `stable=True` (local frames inside the former chain formulas) it gives T 5.8 / 6.1,
   H 3.8 / 4.5 (ranges and thresholds) -- the bounds move but stay C^1-limited, because the chain formulas, not the
   frame, carry the cancellation. So the change is not the T/H frame switch of rule 3v but the evaluation
   algorithm of the new library (classical frame with the new kernels already gives the new results).
4. tab:e15-shift, p != q: the "substituted" basis is not the same object in the two libraries. The former core
   moved the origin of the whole chain of interval k to x_k (one frame per interval), which is the minimal-spline
   basis of the shifted space and reproduces phi(t - x_k) exactly (residual 1e-16). The new library, when the
   non-invariant (1, sinh pt, cosh qt) is declared shift-invariant, evaluates every kernel and every chain
   coefficient in the frame of its own interval, so neighbouring intervals use different frames: the result is
   still a partition of unity (1e-16) but reproduces phi only to 1e-3..9e-3 and differs from the true basis by
   0.038..0.21 instead of 0.043..0.33. Both show the substitution (max|omega_shift - omega| = O(1)); the verdict
   (moving the origin is illegal at p != q) is unchanged, the printed residuals of that block change.

## Criterion 3
Rank-deficient matrices: T at gamma*h = 2pi (scale_scan rows T|6.2831853|10 and |40): cond Gamma 1.6e17 / 3.0e16,
cond A 1.05e16 / 1.06e16 (former: NaN, construction failed); outcome equal (rejected: PU error 3, reproduction 9).
Machine-level rows (rule 3a, both values below 1e-11, classical frame): 15 rows (pou/repro/c1 ~1e-16..1e-12).

## Decision needed (author)
Rule 3v does not cover this case (the frame switch does not explain it; tables and verdicts change), so E15 is
stopped. Options: (a) accept the new library as the reference: tab:e15-range and the range claims of the
manuscript are replaced ("no failure of the checks up to gamma*h, kappa*h = 12 except the degenerate points
gamma*h = 2pi m; the former bounds 5.8 / 4.1 were the rounding of the former evaluation"), tab:e15-stability last
two columns and tab:e15-shift renewed; (b) keep the published tables as a record of the former implementation and
add a remark. tab:e15-scale (conditioning) is unaffected either way.

Text consequence (for ML-CORRECTIONS.md): every statement that the working range of T / H is bounded at
gamma*h ~ 5.8 / kappa*h ~ 4.1 by the C^1 tolerance, that eps_PU ~1e-15, and the p != q residual values, refer to
the former implementation; the conditioning results (tab:e15-scale, cond columns) stand.

## Decision (2026-11-11)

The new library is the reference. The published range/stability/shift results measure the rounding of the former
`core` chain formulas, not the spaces: against mpmath (50 digits) H at kappa*h = 8 has error 2.1e-6 in the former
evaluation and 1.8e-14 in `minimal_kan.basis`; the C1 tolerance that bounded the working range measured that rounding.
`results/` keeps the analysis of the stored run (criterion 1, byte-identical tables) as the record of the published run;
the recomputed analysis on `minimal_kan.basis` is the correct one for any new statement.
Unchanged: tab:e15-scale (conditioning in the shape parameter), cond Gamma / cond A, "window near pi all ok",
"the shift is not admissible at p != q".
Text consequence (deferred to the single ML-manuscript pass): the working-range limits gamma*h ~ 5.8 / kappa*h ~ 4.1,
eps_PU ~ 1e-15 and the p != q shift residuals belong to the former evaluation; with the new library T and H show no
failure up to 12 at both tolerances and eps_PU, eps_phi ~ 1e-16 — tab:e15-range, tab:e15-stability (last two columns)
and tab:e15-shift are to be regenerated from the new library and the related statements revised.
