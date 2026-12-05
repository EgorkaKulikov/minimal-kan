# Migration of EC2 (training part) -> experiments/edge-training-stability

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.
Former source: `experiments/kan2/scripts/run_ec2.py, ec2_common.py, ec2_nets.py, summarize_ec2.py (+ es5_models.py, es5_train.py, es5_problems.py, ec1_common.py); raw experiments/kan2/raw/EC2-<cfg>_<variant>.json (read in place), EC2t-*.json (read only)`.
## Criterion 1: analysis of the stored raw data
`mkbench analyse` on the 261 stored records (45 parts `EC2-<cfg>_<variant>.json`, read in place) plus the stored
EC2t timing files (read only): `results/tables/EC2-summary.txt` is byte-identical to the former
`experiments/kan2/raw/EC2-summary.txt` (`cmp`; `compare_tables` = []); all 45 per-part `summary` blocks of the former
raw files are reproduced (compare_json rtol 0). Verdicts: H-EC2a REFUTED (stored timing, ratio_adam P1k2 1.228,
P2m2 1.183 -- read, not recomputed); H-EC2b PARITY in all four cells (E_B/E_nodal 0.982 / 0.983 / 0.982 / 0.843,
nodal worse in 7 / 8 / 8 / 10 of 10 seeds, p = 0.344 / 0.109 / 0.109 / 0.00195), 0/261 failures.

**Which raw feeds tab:C-nodal (card left it open).** `tab:C-nodal` (new-kan2 sec8, section "Nodal values and coefficients
during training") is exactly the H-EC2b block of EC2-summary.txt: the theta / interp arms of EC2 at [2,R,1]
(`EC2-P1k2_{B,theta,interp}.json`, `EC2-P2m2_{B,theta,interp}.json`), no separate run. The manuscript's "first problem"
= P1 k=2, "second" = P2 m=2, "quasi-interpolatory" = theta, "interpolatory" = interp. EQ1 (qi_e) does not feed it.
`tab:C-damped` is NOT fed by EC2: its numbers (6.8e-5 vs 4.43e-2, 12 comparisons, 0.712 / 0.245 ms) come from EX2 (= EC5,
`EX2-EX2_train_s*.json`, `EX2-timing.json`, `EX-summary.txt`) -- it migrates with EX1+EX2+EC4. The EC2t timing ratios
1.18-1.23 / 1.93-2.99 (sec1, sec8 "Step time", sec9) belong to timing_e.
## Criterion 2: resample
| part | records | beyond | max_rel |
|---|---|---|---|
| [1,1] all variants (f2e2, ET15, EP27) | 81 | 0 | 0 |
| P1k2 B/theta/interp/spec/mlp | 50 | 0 | 0 |
| P1k2 CB3 | 10 | 10 | 0.177 |
| P1k2 CHEB | 10 | 10 | 0.195 |
| P1k2 FOURIER | 10 | 10 | 0.00144 |
| P1k2 RBF | 10 | 10 | 0.295 |
| P2m2 B/theta/interp/spec/mlp | 50 | 0 | 0 |
| P2m2 CB3 | 10 | 10 | 0.0178 |
| P2m2 CHEB | 10 | 10 | 0.283 |
| P2m2 FOURIER | 10 | 10 | 0.594 |
| P2m2 RBF | 10 | 10 | 0.0256 |

Full resample: all 261 stored records recomputed by the new suite (two processes, 2 torch threads as stored,
~17 min), compared field by field (E, E_init, reached, s_adam, k_lbfgs, n_params, all 85 checkpoints; t_train / t_wall
ignored). **181 records are bit-identical** -- every [1,1] record (81, all nine variants incl. CB3/CHEB/RBF/FOURIER and
theta-hat) and at [2,R,1] every B, theta, interp, spec and MLP record (100). In particular all 60 records behind
tab:C-nodal / H-EC2b (B, theta, interp on P1k2 and P2m2) are reproduced bit for bit, so the table is unchanged.
The 80 [2,R,1] competitor records (CB3, CHEB, RBF, FOURIER on P1k2 and P2m2; layers `baselines.EdgeKANLayer`, former
`BasisKANLayer`) start from bit-identical weights and E_init; the first checkpoint difference is 1e-16 (Adam step
100-250), it grows along the trajectory (e.g. P2m2 CB3 seed 1: 3e-16 at Adam 3000, 4e-13 after LBFGS 1, 1e-5 at
LBFGS 11, 3.9e-4 final). S_tol (reached, s_adam, k_lbfgs) is identical in all 261 records.

## Rules applied
- 3a: E of the [1,1] spec / spec_hat runs on ET15, EP27 (oracle controls, 1e-16...4e-15) are below 1e-12 -- equal exactly anyway.
- 3b: reported quantities = E (part medians, spreads, H-EC2b ratios and sign counts) and S_tol; secondary trajectory fields (checkpoints after the first difference) listed, not compared. No secondary-only differences outside the 80 competitor records.
- 3g (two branches): (i) sensitivity_check, 24 jobs (P1k2/P2m2 x CB3/CHEB/RBF/FOURIER x seeds 1-3), former code (tag pre-arch-2026-11, git archive) reproduces the stored E exactly (rel 0) in all 24; weights x(1+eps), eps in {+-2^-52, +-2^-50, +-2^-48}, shift E by up to 0.0011...0.40; 23/24 jobs within the margin; one job flagged by the margin 10: P2m2 CB3 seed 1 -- port shift 3.91e-4 vs max perturbation shift 2.68e-5 (14.6x). (ii) Branch for families without a stable switch: CB3/CHEB/RBF/FOURIER have no T/H frames; initial weights and E_init are bit-identical, the forward pass differs by at most 1.2e-16 (abs, init check of all 45 cells) (EdgeKANLayer sums the inputs in one einsum instead of the former per-input matmuls, as for KAN-cub in pde-separable-sums), and the old/new difference grows with the epochs from ~1e-16 (Adam 3000: 3e-16 -> LBFGS 1: 4e-13 -> final 3.9e-4 on the flagged job). By (ii) the flagged job is trajectory chaos, not a port defect; it is listed for the author.
- Verdict / table stability: with all 261 fresh records the analysis gives H-EC2a REFUTED (stored timing) and H-EC2b with identical ratios, sign counts and p (bit-identical inputs); S_tol counts identical in every cell; no failures. Only the descriptive competitor lines of the raw summary move: P1k2 CB3 E_med 0.00256 -> 0.00248 (spread 2.34 -> 2.75), CHEB spread 314 -> 284, RBF 0.0111 -> 0.0113; P2m2 CHEB spread 101 -> 105, FOURIER 0.00264 -> 0.00138 (spread 622 -> 644; median of two clusters 4e-4...0.23, FOURIER is a control), RBF 0.0287 -> 0.0291. None of these is cited in new-kan2.
- 3, 3v: not triggered (no LSQ; no T/H frames in EC2 -- TExp, ExpTrig, ExpPair, Trig, Poly bases are bit-identical).
- Timing (EC2t): not run, not compared (rule for timing experiments); H-EC2a and the time columns are read from the stored EC2t files; their migration check belongs to timing_e.

## Sensitivity check (rule 3g)
Former code with initial weights x(1+eps), eps in {2.22e-16, -2.22e-16, 8.88e-16, -8.88e-16, 3.55e-15, -3.55e-15}; chaotic if the port shift is at most 10x the maximum shift over all eps.
| job | stored | old | new | rel_perturbation_min | rel_perturbation | rel_port |
|---|---|---|---|---|---|---|
| P1k2 CB3 seed 1 | 0.00357 | 0.00357 | 0.00354 | 0.00281 | 0.042 | 0.0105 |
| P1k2 CB3 seed 2 | 0.0045 | 0.0045 | 0.0053 | 0.00927 | 0.138 | 0.15 |
| P1k2 CB3 seed 3 | 0.00217 | 0.00217 | 0.00219 | 0.0011 | 0.0558 | 0.00971 |
| P1k2 CHEB seed 1 | 0.0018 | 0.0018 | 0.00174 | 0.01 | 0.399 | 0.0365 |
| P1k2 CHEB seed 2 | 0.00226 | 0.00226 | 0.00223 | 0.000455 | 0.02 | 0.0112 |
| P1k2 CHEB seed 3 | 0.413 | 0.413 | 0.412 | 4.32e-05 | 0.00108 | 0.00112 |
| P1k2 FOURIER seed 1 | 0.48 | 0.48 | 0.48 | 2.6e-06 | 8.86e-06 | 1.74e-06 |
| P1k2 FOURIER seed 2 | 0.277 | 0.277 | 0.277 | 2.92e-05 | 0.000169 | 0.000152 |
| P1k2 FOURIER seed 3 | 0.274 | 0.274 | 0.274 | 4.46e-06 | 0.000125 | 4.38e-06 |
| P1k2 RBF seed 1 | 0.0172 | 0.0172 | 0.0173 | 0.00131 | 0.0177 | 0.00609 |
| P1k2 RBF seed 2 | 0.0115 | 0.0115 | 0.0111 | 0.0182 | 0.177 | 0.0345 |
| P1k2 RBF seed 3 | 0.0108 | 0.0108 | 0.0114 | 0.0144 | 0.101 | 0.0536 |
| P2m2 CB3 seed 1 | 0.0526 | 0.0526 | 0.0526 | 7.68e-06 | 2.68e-05 | 0.000391 |
| P2m2 CB3 seed 2 | 0.0253 | 0.0253 | 0.0248 | 0.0135 | 0.0495 | 0.0178 |
| P2m2 CB3 seed 3 | 0.0525 | 0.0525 | 0.0525 | 8.51e-07 | 1.07e-05 | 2.21e-06 |
| P2m2 CHEB seed 1 | 0.002 | 0.002 | 0.0019 | 0.00785 | 0.0628 | 0.0506 |
| P2m2 CHEB seed 2 | 0.0614 | 0.0614 | 0.0614 | 3.61e-05 | 0.000919 | 0.000208 |
| P2m2 CHEB seed 3 | 0.0614 | 0.0614 | 0.0614 | 3.58e-05 | 0.000262 | 0.000159 |
| P2m2 FOURIER seed 1 | 0.00483 | 0.00483 | 0.0048 | 0.00446 | 0.211 | 0.00628 |
| P2m2 FOURIER seed 2 | 0.226 | 0.226 | 0.224 | 1.5e-10 | 0.0078 | 0.0078 |
| P2m2 FOURIER seed 3 | 0.000367 | 0.000367 | 0.000355 | 0.071 | 0.198 | 0.0331 |
| P2m2 RBF seed 1 | 0.0201 | 0.0201 | 0.0202 | 0.000769 | 0.00512 | 0.00338 |
| P2m2 RBF seed 2 | 0.0309 | 0.0309 | 0.0309 | 0.000163 | 0.000458 | 0.000355 |
| P2m2 RBF seed 3 | 0.0309 | 0.0309 | 0.0309 | 2.96e-05 | 0.000376 | 0.000182 |

Verdict: **port defect**.

The tool verdict is triggered by one job (P2m2 CB3 seed 1, 14.6x the max perturbation shift, margin 10); the other 23 jobs are chaotic. Rule 3g branch (ii) applies to it (no stable switch, bit-identical start, divergence growing from 1e-16 along the epochs); the job's E stays at 0.0526 (rel 3.9e-4), far from any threshold. Decision recorded as chaotic; listed for the author.

## Decision
Migrated. Criterion 1 exact (EC2-summary.txt byte-identical, 45 part summaries, verdicts H-EC2a/H-EC2b);
criterion 2: full resample of 261 records, 181 bit-identical incl. every record behind tab:C-nodal; 80 [2,R,1]
competitor records by rule 3g (trajectory chaos; one job above the 10x margin of the perturbation check, explained by
branch (ii)); verdicts, S_tol counts and the manuscript tables unchanged.

## Text consequence
Text consequence: precision of citation -- only for the CB3/CHEB/RBF/FOURIER competitor numbers at [2,R,1] in
EC2's raw summary (not cited in the new-kan2 manuscript). sec8 `tab:C-nodal` and its preceding paragraph (0.843-0.983; 7, 8, 8, 10 of 10;
p=0.00195; no failures), and the sec1/sec9 statement about nodal values: **no corrections** -- all 60 records reproduced bitwise.
sec8 `tab:C-damped`: EC2 does not feed it (source EX2 = EC5); checked when porting EX1+EX2+EC4. Step times
1.18-1.23 / 1.93-2.99 (sec1, sec8, sec9; H-EC2a) are stored EC2t, checked in timing_e. Phase 5 changes only the data path
(experiments/kan2 -> experiments/edge-training-stability).
