# Migration of E8 -> experiments/shape-estimation
Former source: `experiments/paper-ml/E8/scripts/{run_e8_shape.py,run_e810_fixups.py,make_tables_figures_e810.py}; raw rerun2 (commit 52f7a0e)`.
## Criterion 1: analysis of the stored raw data
`mkbench analyse shape-estimation` on the 250 stored cells (read in place from `historical external manuscript source (not included)/E8/raw/E8-shape.json`
and `E810-fixups.json`) rebuilds every section of both former raw files at rtol 0: `grad_path`, `q1_two_stage`
(60), `q2_joint` (144), `practicality` (12), `cost`, `failure_modes` (12), `A_e8_aggregates`, `B_H1_multiseed`
(8 rows; stored only), `C_eval_grid`, `C_ratio_stability`, `D_layer_scan` (empty, GRANT_Y1_ONLY), `E_grad_decay`.
Tables `table-e8-{estimate,practicality,failure}.tex` are byte-identical to `historical external manuscript source (not included)/E8/tables/` after the
`% GENERATED` line.  Manuscript numbers (`statements`): Q1 median deviation 1.913 % (true median, part A), max
2.841 %; practicality gain 17.27-741.8, median 27.58, all above B; Q2 converged 59/144 (T 55/96, H 4/48);
failure modes at the range edge 7/12.  Part B of the fixups (E10 H1 multi-seed) is checked by criterion 1 only:
its generator `run_e10_anomaly.py` is not in the repository (card E8), the script is not recreated.

Port notes.  Q1 / practicality / failure modes / part C on `minimal_kan.{basis,fit,baselines}` (`_e8_fit.py`):
stable local frames `LocalTrig` / `LocalHyp`; the scan grid is built in float64 (the former code ran with
`torch.set_default_dtype(float64)`; a float32 logspace moved the scan points by 1e-8 and the estimate by up to
1.9e-7).  Gate: the construction-time Wronskian check of `minimal_kan.basis` is off -- for H at kappa h >= 1.67
(n = 20) it reports a sign change of a Wronskian that has none (overflow of the numeric check), the former gate
accepted those points; the former criterion Q4 (reproduction of phi, `_e8_gate.py`) is ported, because it is
the one criterion that rejected scan points (H, kappa h = 1.247 at n = 10 and 0.695 at n = 20: 3.7e-11 / 3.4e-11
> 1e-11), so `n_evals` = 57 / 58 and `n_rejected` = 1 / 0 are reproduced exactly.  Q2 on `minimal_kan.nn.KAN` +
`minimal_kan.fit.shape.make_reparam` trained by `minimal_kan_bench.training.train` (check every step on test,
`legacy_stop_on_test`, no stop tolerance; the minimum over the former log points every 25 epochs is taken from
the curve; the shape of the final state is read before `train` restores its report state).
## Criterion 2: resample
| part | records | beyond | max_rel |
|---|---|---|---|
| q1 (60) | 60 | 0 | 6.67e-10 |
| practicality (12) | 12 | 0 | 4.3e-10 |
| failure modes (12) | 12 | 2 (3a) | 0.381 |
| eval grid C (4) | 4 | 0 | 2.83e-16 |
| grad decay E (7) | 7 | 0 | 0 |
| gradient path (2) | 2 | 2 rel_err (3v) | 0.966 |
| cost (1) | 1 | time only |  |
| q2 seed 11 (48 of 144) | 48 | 1 (3g) | 0.0162 |

Cells re-run with the port (task.run_step, one thread, `resample_e8.py`, logs `full.log`, `q2.log`, `q2rev.log`):
all 98 cells without training (Q1 60, practicality 12, failure modes 12, cost 1, eval grid 4, decay 7, gradient
path 2) -- full recomputation as the card asks; Q2: the 48 cells of seed 11 (all 6 targets x 2 n x 4 starts; 1/3
of the 144 runs, ~25 s each, two processes, 13 min).  Time fields (`t_lsq_ms`, `seconds`) are not compared.

## Rules applied
- Rule 3a (below 1e-12, by outcomes): 63 values -- Q1 36 (`e_val`/`e_test` of exactly matched T at ~1e-16), the 12 oracle errors `e_true` of practicality (e.g. 7.51e-16 -> 5.34e-16), 2 B ceilings of `poly` in the failure modes (8.48e-16 -> 5.25e-16) and their ratio `gain` (8.1e-9 -> 5.0e-9, B at machine level, rel 0.38), 13 Q2 values (`rmse` ~4e-16, `rel_dev` ~2e-14 of runs that hit the exact parameter).  Two table cells change at this level only: column E(gamma*) of tab:e8-practicality (12 entries, all ~1e-15) and E(B) of `poly` in tab:e8-failure (8.48e-16 -> 5.25e-16, 8.77e-16 -> 8.85e-16); the gain column and every verdict are unchanged.
- Rule 3v (stable frames): gradient-path check (`grad_path`, not in tables): `grad` within 3e-12; the central difference `fd` (eps = 1e-6 in theta, amplifies rounding by 1e10) moves by 4e-8 (T) / 8e-7 (H) and `rel_err` by up to 0.97 relative (1.08e-8 -> 3.70e-9, 8.25e-8 -> 2.81e-9).  The former code at the stored commit 52f7a0e (classical frames (1, sin, cos) / (1, sh, ch) in `ReparamTrigGenerating` / `ReparamHyperbolicGenerating`, `gp_old.py`) reproduces all ten stored values exactly; the current core with the local frame gives fd = 0.1035518338 for H (stored 0.1035517556, port 0.1035518409) -- the same order of difference.  Verdict `passes` (rel_err < 1e-5) unchanged for T and H.
- Rule 3b (training, reported at 1e-5): Q2 323 compared numbers, 310 within 1e-6 or below 1e-12; final shape `final_gh` / `physical` max rel 3.1e-6, `edge` 2.4e-6 (reported_ok); open beyond 1e-5: one run, sinh(3), n = 10, start 2.5 -- `rmse` 9.0293e-5 -> 9.1783e-5 (rel 1.6e-2), `rel_dev` 0.102941 -> 0.102944 (3.3e-5).
- Rule 3g (trajectory sensitivity) for that run, former code at 52f7a0e (`old52/q2_old.py`, one thread): see the table below.  The perturbation 2^-50 of the initial coefficients moves `rmse` by 3.0e-2 and `rel_dev` by 1.1e-5, the port by 1.6e-2 and 3.3e-5 -- within 10x: chaotic (rounding growth along 3000 Adam steps on a run that ends at the range-edge drift of kappa h); compared by verdicts: converged (< 5 %) 17/48 stored and fresh, no flip; edge (> 0.95) no flip.
- Rule 3: no rank-deficient least-squares cells (ceilings and scans are full-rank; the Q4 gate excludes the two points where the reproduction check fails).
- Secondary fields (3b): none stored.  Not compared: time (`t_lsq_ms`, `seconds`), gate reason texts.

## Sensitivity check (rule 3g, perturbation 8.88e-16)
| job | stored | old | old_perturbed | new | rel_perturbation | rel_port |
|---|---|---|---|---|---|---|
| sinh(3) n=10 start=2.5 seed=11: rmse | 9.03e-05 | 9.03e-05 | 9.31e-05 | 9.18e-05 | 0.0304 | 0.0162 |
| sinh(3) n=10 start=2.5 seed=11: final_gh | 0.662 | 0.662 | 0.662 | 0.662 | 9.82e-07 | 3.1e-06 |

Verdict: **chaotic**.

## Decision
Migrated.  Criterion 1 exact (rtol 0, tables byte for byte).  Criterion 2: all 98 non-training cells within
6.7e-10 above 1e-12 (Q1 estimates `est` equal bit for bit, `n_evals` / `n_rejected` equal), the gradient-path
`fd` / `rel_err` under rule 3v; Q2 sample 48/144 within 1e-5 except one run accepted under rule 3g.  Tables
from the fresh records: tab:e8-estimate identical; tab:e8-practicality and tab:e8-failure differ only in
machine-level entries (rule 3a).  No verdict, trend or table value above 1e-12 changed.

## Text consequence
Text consequence: citation precision.

- Q2 per-run test errors (e.g. `rmse` of sinh(3), n = 10, start 2.5) are reproducible only to ~2 digits (the
  former code itself moves them by 3 % under a 2^-50 perturbation): quote Q2 by counts (converged 59/144, T 55/96,
  H 4/48) and two significant digits -- as the manuscript does.
- Machine-level numbers (E(gamma*) ~1e-15 in tab:e8-practicality, E(B) of `poly` in tab:e8-failure) are noise:
  if quoted, say "at the rounding level (~1e-15)", not the printed mantissa.
- Unchanged: Q1 median 1.91 % (true median; not 2.35 % of E8-shape.txt), max 2.84 %; gain 17.3-742, median 27.6.
