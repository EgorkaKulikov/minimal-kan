# Migration of EC1 -> experiments/coefficients-to-tolerance

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Former source: `experiments/kan2/scripts/{run_ec1.py, ec1_common.py, ec1_util.py, ec1_rules.py, ec1_dense.py,
summarize_ec1.py}` (batch `rerun_ec.sh`, default group, 20 parts), library `minimal_kan.kan2.{basis, families,
generating, lsq, grids, competitors}`, helpers `es_common.py`, `es24_common.py`, `es_exact.py`, `search_theta.py`.
New code: suite `bench/src/minimal_kan_bench/suites/kan2_compare_e/ec1/` (task `kan2-ec1`, analysis kind
`ec1-param-count`) on `minimal_kan.{basis, fit, baselines}` only; `_exact.py` / `_search.py` are verbatim copies
of `ode_e/_exact.py` / `shape_e/_search.py` (a suite imports no other suite), `_base.py` holds the parts of
`es_common` / `es24_common` that EC1 uses. Former competitors are `minimal_kan.baselines.kan2_*` (same values).

## Criterion 1: analysis of the stored raw data

`mkbench analyse experiments/coefficients-to-tolerance` on the stored `experiments/kan2/raw/EC1-all.json`
(90 pairs, 1636 level records + 244 dense-n records, read in place via `task_params.legacy`):
- `results/tables/EC1-summary.txt` is **byte-identical** to `experiments/kan2/raw/EC1-summary.txt` (269 lines,
  incl. «classify(cache) == stored censor: True», the H-EC1 block, the forecast-vs-fact block, derivatives,
  controls, e_theta); checked by `compare_tables` in the test.
- The per-pair summaries (N_tol, N_tol_strict, ill_cond, C, p, forecast, forced_unreached for 16 metric/tau
  keys) recomputed from the records equal the stored ones exactly (0 differences, rtol 0 here; the test uses
  rtol 1e-12 because rates/forecasts are recomputed).
- Verdict unchanged: H-EC1 68 cells {WIN 22, not_comparable 8, ceiling 32, both_fu 4, A-4 2}, REFUTED by
  ET:0.5,3 spec+0.05 vs B E@1e-4 and EP:2,7 spec_hat_n vs B E@1e-4.

External reference fixed (card, item a): `summarize_ec1.py:54` parsed the p4 §6 forecast table from
`archive/docs/kan2/plans/experiment-plan-EC-p4.md` (removed in phase 5). The 22 table lines (plan lines 26–47)
are copied verbatim into `analysis.yaml` (`forecast_p4`) and the analysis reads them from there; the
forecast-vs-fact block of the summary is reproduced byte for byte from the copy.

## Criterion 2: resample

Full recompute (not a sample) of all 90 pairs with the new code, 2 processes, ~400 s CPU (former run 293 s):

| part | records | beyond rtol 1e-6 (atol 1e-12) | max rel (rtol 0) |
|---|---|---|---|
| level records (16 scan + 2 aux levels; spec_hat_n x 5 data seeds) | 1636 | 0 | 0.0 |
| dense-n records (A-29 (d)) | 244 | 0 | 0.0 |
| EC1-summary.txt from the fresh run | 269 lines | byte-identical | — |

The recompute includes the A-21 theta-hat searches (spec_hat on 7 targets, spec_hat_n with 5 data seeds on
ET(1,5), EP(2,7), TE(20)): theta and every E, E_d1, E_d2, cond equal the stored values bit for bit, so the flat
minima of the theta search did not move on this platform. Only `t` (wall time per level) is not compared.
Test `test_quick_resample_matches` (reference_platform) recomputes the two pairs of the fragile cell and the
TE(20) spec_hat pair in ~10 s.

## Fragile verdict cell (card, item b): ET:0.5,3 spec+0.05 vs B, E@1e-4

The cell decides one of the two refutations. Scan: N_s = 27, N_x = 48 (ratio 1.78, in the band [1.5, 2.5]);
dense n (A-29 (d)): N_s = 23, N_x = 45 -> 45 < 2·23 = 46 -> A-4. At N_s = 22 the outcome would be WIN (45 ≥ 44);
E_spec(22) exceeds τ by **1.457 %**. Recomputed by the port, by the former code (`experiments/kan2/scripts`,
`minimal_kan.kan2`) and by the former code with perturbations eps ∈ {±2⁻⁵², ±2⁻⁵⁰, ±2⁻⁴⁸}
(`migration.sensitivity_check`; deterministic LSQ, so the perturbed "weights" are (i) the shape parameter
θ·(1+eps) and (ii) the fit data y·(1+eps·z), z ~ N(0,1) seed 0):

| side | N | stored E | port E | E/τ − 1 | old vs stored | port vs old | max shift θ·(1+eps) | max shift data |
|---|---|---|---|---|---|---|---|---|
| spec+0.05 | 22 | 1.014574807731e-04 | same | +0.0146 | 0 | 0 | 9.3e-14 | 2.3e-14 |
| spec+0.05 | 23 | 8.685439673526e-05 | same | −0.1315 | 0 | 0 | 1.7e-13 | 2.1e-14 |
| spec+0.05 | 24–27 | 7.49e-05 … 5.01e-05 | same | −0.25 … −0.50 | 0 | 0 | ≤ 3.9e-13 | ≤ 3.7e-14 |
| B | 44 | 1.027222107173e-04 | same | +0.0272 | 0 | 0 | 0 | 2.2e-14 |
| B | 45 | 9.563341697024e-05 | same | −0.0437 | 0 | 0 | 0 | 1.9e-14 |
| B | 46–48 | 8.92e-05 … 7.79e-05 | same | −0.11 … −0.22 | 0 | 0 | 0 | ≤ 5.2e-14 |

Verdict of `sensitivity_check`: **chaotic** in both modes (port shift 0, former code reproduces stored exactly).
The margin of the deciding threshold (1.46 % in E at N_s = 22, 4.4 % at N_x = 45, 2.7 % at N_x = 44) is about
11 orders of magnitude above any rounding-level shift (≤ 4e-13 relative): **the cell outcome A-4 and the
H-EC1 verdict (REFUTED, 2 cells) are stable** under the migration and under rounding perturbations. The
fragility is a property of the design (a 1.5 % excess of τ at one dense-n level decides the cell), not of the
numerics; it remains a substantive caveat for the text (see Text consequence). Script and output:
`~/.veai/temp/mkarch/3/ec1/fragile.{py,json}` (not in the repository).

## Rules applied
- (1) byte-identical summary; (2) full recompute, max rel 0 — no tolerance rule needed.
- (3) rank-deficient / ill-conditioned LSQ matrices (cond > 1e12 or rank defect): only CHEB levels, 9 records,
  max cond 4.7e13; they enter N_tol only through the A-28 (a) exception (as in the protocol) and are reproduced
  exactly, so no outcome-only comparison was needed. RBF/FOURIER ceiling cells (32) are excluded by the
  protocol (A-29 (b)), unchanged.
- (3a) values below 1e-12: compared exactly as well (atol 1e-12 not exercised: 0 differences).
- Forecast (card, item c): `ec1_forecast.py` / `ec1_fc.py` read `raw/probe/EC1-probe.json` and
  `EC1-probe-A30.json`; `raw/probe/` is not in the repository, so the forecast is **migrated as a historical
  record, not recomputed** (the frozen p4 §6 table in `analysis.yaml`; scripts not ported).

## Decision
Migrated. No stop condition: tables and verdicts unchanged, recompute bit-identical.

## Text consequence
new-kan2 `sec8-comparison.tex` `tab:C-params` (B half), section "Special generating functions and known parametrizations",
`tab:A-runs` "32 comparisons, 293 s": **no correction**. Recommended (author's choice, not a migration finding):
where the text cites the refutation by ET(0.5,3), δ=+0.05, keep/state that it rests on a 1.5 % excess of τ at
N=22 (the report says so; the outcome itself is reproducible bit for bit). After phase 5 only the path to data
and scripts changes (experiments/kan2 -> experiments/coefficients-to-tolerance).
