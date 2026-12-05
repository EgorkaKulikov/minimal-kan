# edge-training-stability (former EC2 training part, experiments/kan2)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Protocol: former frozen plan `archive/docs/kan2/plans/experiment-plan-EC-p2.md` (version 4), section 2
"EC2 — training time and stability" (referenced by the docstrings of `experiments/kan2/scripts/run_ec2.py`,
`ec2_common.py`, `ec2_nets.py`, `summarize_ec2.py`). The timing part EC2-t (`ec2_timing.py`, raw `EC2t-*.json`)
belongs to suite timing_e and is not run here; its stored files are only read for H-EC2a and the time columns.

Design (from the plan and the former scripts):
- networks [1,1] on f2 (eps = 1e-2), ET(1,5) on [0,4], EP(2,7) on [0,1], 12 coefficients per edge (n = 10), 3 seeds;
  [2,R,1] on the exact solutions of ES5 P1 (k = 2) and P2 (m = 2), 8 coefficients per edge (n = 6), 10 seeds (A-11);
- edges: B, QI theta / QI interp (param 'nodal'), special theta* (control at [1,1] on ET/EP) and theta-hat of EC1
  ([1,1] only), cubic B (CB3), Chebyshev, RBF, Fourier (control), MLP of equal budget ([2,R,1] only);
- data N_tr = 2000 uniform random points, data seed 12345 (ES5); Adam 3000 full-batch steps, lr 1e-3, then exactly 25
  LBFGS step calls (lr 1, max_iter 20, max_eval 25, history 100, strong Wolfe); no early stop;
- init ml-13: coef / nodal share c in the B coefficient space (nodal v = QI image of the same c); others N(0, 0.1^2)
  of the same seed in their own space;
- tolerance tau (absolute, fixed before the runs): [2,R,1] from ES5 (P1 k=2: 2 * 2.79e-4; P2 m=2: 2 * 4.44e-3);
  [1,1]: max(2 min E_lsq(N_par = 12), 1e-12) over the non-oracle EC1 variants (A-29 (g), ml-7);
- metrics: E_test (relative L2) after training; S_tol = first checkpoint (every 50 Adam steps and after every LBFGS
  call) with E_test <= tau; failure share (A-17: E >= 0.5 or nan); spread max/min with resolution 1e-13 (ml-8).

Hypotheses (in English translation, `experiment-plan-EC-p2.md`):
- **H-EC2a.** In every [2,R,1] cell, the ratio of median step times special/B is ≤1.10. Refuted by one cell >1.10.
- **H-EC2b.** At [2,R,1], the failure rate of nodal (theta, interp) is no greater than that of coef in every cell; median E_test
  nodal/coef uses outcome A-4 and the sign test over seeds (A-11). With 0 failures on both sides, the failure-rate part
  is "uninformative". H-Q1–H-Q4 of EQ1 are not repeated.

H-EC2a is a timing verdict: it is read from the stored EC2t files (not recomputed, not compared by value) and its
migration check belongs to timing_e. Verdicts (stored, `experiments/kan2/raw/EC2-summary.txt`): «H-EC2a: REFUTED»
(ratio_adam P1k2 1.228, P2m2 1.183); H-EC2b: PARITY in all four cells (ratios 0.982, 0.983, 0.982, 0.843; sign test
p = 0.344, 0.109, 0.109, 0.00195), failures 0/10 everywhere («uninformative»). No new hypotheses are introduced.

Manuscript: new-kan2 sec8 `tab:C-nodal` is built from the H-EC2b block of this experiment (see MIGRATION.md);
`tab:C-damped` is built from EX2 (= EC5), not from EC2.
