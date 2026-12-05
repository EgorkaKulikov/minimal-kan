# Migration of ES5 -> experiments/pde-separable-sums

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.
Former source: `experiments/kan2/scripts/run_es5.py, es5_problems.py, es5_models.py, es5_train.py, es5_deterministic.py, summarize_es5.py; raw experiments/kan2/raw/{ES5-P*.json, ES5-deterministic.json} (read in place)`.
## Criterion 1: analysis of the stored raw data
`mkbench analyse` on the 546 stored records (57 parts `ES5-P*.json` + `ES5-deterministic.json`, read in place):
`results/tables/ES5-summary.txt` is byte-identical to the former `experiments/kan2/raw/ES5-summary.txt` (`cmp`;
`compare_tables` = []). Verdicts reproduced: H-ES5.1 CONFIRMED (max E_inf 3.46e-15, 12 cfg); H-ES5.2 REFUTED,
determined 7 = 6 WIN + 1 PARITY (P2 m=1: medS 2.97e-3, medB 2.28e-3, med(EB/Es) 0.779, seeds 0/10);
H-ES5.3 CONFIRMED (5 LOSS); budget check P1 k=1 independent, P2 m=1 not (x2: spec vs cub PARITY instead of WIN).
## Criterion 2: resample
| part | records | beyond | max_rel |
|---|---|---|---|
| deterministic (36: spec-i0, B-i0, A1d x 12 cfg) | 36 | 0 | 0 |
| P2-1-spec (10 seeds) | 10 | 0 | 0 |
| P2-1-B (10 seeds) | 10 | 0 | 0 |
| P2-1-det (spec-i, B-i, A1) | 3 | 0 | 0 |
| P2-1-mlp (seeds 0-2) | 3 | 0 | 0 |
| P1-1-spec / P1-1-B (seeds 0-4) | 10 | 0 | 0 |
| P2-1-spec-x2 / P2-1-B-x2 (seeds 0-1) | 4 | 0 | 0 |
| P2-1-cub (10 seeds) | 10 | 10 | 0.245 |

Resample by the new suite (minimal_kan.nn / baselines / fit, two processes, ~6 min), 86 records, compared with
the stored ones field by field (all metrics; t_sec ignored). 76 records equal the stored ones EXACTLY (max rel 0,
every field, including 148 values below 1e-12 -- E, E_inf, E_dx, E_dy of the exact representations, rule 3a: equal
anyway). **The cell on which H-ES5.2 REFUTED rests -- P2 m=1, spec vs B, all 10 seeds of both sides -- is
reproduced bit for bit** (PARITY, med ratio 0.779, B better in 10/10).

P2-1-cub (KAN-cub rival, 10 seeds): initial weights, forward pass, loss and first gradient equal the former code
(weights bit-identical after the fix a794d86 of the per-input draw order; forward max abs diff 8.3e-17, grad rel
<=1.6e-16: `EdgeKANLayer` evaluates the sum over inputs as one einsum instead of per-input matmuls); E differs by
rel 1.8e-9...0.245 after 3000 Adam + 25 LBFGS steps. Rule 3g below: chaotic.

## Rules applied
- 3a: 148 values below 1e-12 in the recomputed records (deterministic E/E_inf/E_dx/E_dy at exact representation) -- equal exactly, outcomes identical.
- 3b: reported quantities = E of the trained variants (medians, paired ratios); secondary loss_final listed, not compared: differs only in the 10 P2-1-cub records (same trajectory chaos).
- 3g: P2-1-cub, 10 seeds -- former code (tag pre-arch-2026-11) reproduces the stored E exactly (rel 0); weights x(1+eps), eps in {+-2^-52, +-2^-50, +-2^-48}, shift E by up to 1e-8...0.63; the port shift is at most the maximum perturbation shift for every seed (largest: seed 3, 0.245 vs 0.252): verdict chaotic.
- Verdict stability: the outcomes with the resampled cub records are unchanged (spec vs cub on P2 m=1: LOSS, med ratio 0.301 stored / 0.300 port, 10/10 seeds for cub); all H-ES5.1-3 verdicts, all 7 H-ES5.2 outcomes and the budget check identical.
- Robustness of the P2 m=1 PARITY (former code, seeds 0-2, spec and B weights x(1+eps) for all six eps): EB/Es stays in 0.716...0.967 (stored 0.785, 0.963, 0.718); the WIN threshold is 2 and B is better in every perturbed pair -- the cell cannot flip by rounding.
- 3, 3v: not triggered (no rank-deficient reported cell; no T/H frames in ES5 -- Trig/TExp/ExpTrig/Poly unchanged).
- Not recomputed (budget <=30 min): other configurations' trained parts and the x2 cub/mlp parts; they use the same code paths as the recomputed cells (spec/B: exact; cub: chaotic).

## Sensitivity check (rule 3g)
Former code with initial weights x(1+eps), eps in {2.22e-16, -2.22e-16, 8.88e-16, -8.88e-16, 3.55e-15, -3.55e-15}; chaotic if the port shift is at most 10x the maximum shift over all eps.
| job | stored | old | new | rel_perturbation_min | rel_perturbation | rel_port |
|---|---|---|---|---|---|---|
| P2 m=1 cub seed 0 | 0.00117 | 0.00117 | 0.00117 | 5.08e-07 | 0.00032 | 3.04e-05 |
| P2 m=1 cub seed 1 | 0.000635 | 0.000635 | 0.000631 | 0.00839 | 0.625 | 0.00535 |
| P2 m=1 cub seed 2 | 0.0011 | 0.0011 | 0.0011 | 1.08e-09 | 1e-08 | 1.8e-09 |
| P2 m=1 cub seed 3 | 0.000794 | 0.000794 | 0.000599 | 0.0641 | 0.252 | 0.245 |
| P2 m=1 cub seed 4 | 0.000873 | 0.000873 | 0.000875 | 0.00558 | 0.155 | 0.00241 |
| P2 m=1 cub seed 5 | 0.000715 | 0.000715 | 0.000712 | 0.0054 | 0.0117 | 0.00549 |
| P2 m=1 cub seed 6 | 0.00167 | 0.00167 | 0.00167 | 2.07e-06 | 0.00172 | 8.78e-05 |
| P2 m=1 cub seed 7 | 0.000857 | 0.000857 | 0.000727 | 0.0555 | 0.212 | 0.152 |
| P2 m=1 cub seed 8 | 0.000873 | 0.000873 | 0.000858 | 0.08 | 0.166 | 0.0175 |
| P2 m=1 cub seed 9 | 0.000817 | 0.000817 | 0.000817 | 0.000738 | 0.184 | 0.000292 |

Verdict: **chaotic**.

## Decision
Migrated. Criterion 1 exact (summary byte-identical); criterion 2: 76/86 records exact, 10 KAN-cub records
by rule 3g (chaotic), verdicts and tables unchanged.

## Text consequence
Text consequence: precision of citation. The new-kan2 manuscript (sec5 `tab:S-pde` and nearby paragraphs, sec8 row
"partial differential equations … gain 6; Helmholtz m=1 — significant difference below the threshold") needs no correction:
it cites only spec, B, A1, and budget x2 spec -- these cells reproduce (spec/B P2 m=1 and P1 k=1, x2, det:
bitwise). Cubic KAN and MLP are not mentioned in the ES5 text; their numbers (only in raw/ES5-summary.txt §6–7) after
the port reproduce by outcome rather than by number (KAN-cub P2 m=1: median 8.65e-4 stored / 8.37e-4 recomputed --
trajectory chaos, rule 3g). Phase 5 changes only the data path (experiments/kan2 → experiments/pde-separable-sums).
