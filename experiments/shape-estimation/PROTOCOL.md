# Protocol: shape-estimation (former E8)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

There is no separate protocol file for E8 among the author's working protocols (not published); the protocol is the
docstring of the former scripts, quoted in English below. No hypotheses are added here.

## `experiments/paper-ml/E8/scripts/run_e8_shape.py` (lines 3-16)

> E8 -- estimating the shape parameter from data.
>
> Addresses the reviewer's question: "How does the user know gamma or
> kappa? ... Is this a practically applicable inductive bias or merely an
> oracle experiment?"
>
> Parts:
>   1. (Q1) two-stage estimation: scan over gamma*h, coefficients by direct least squares,
>      selection on the VALIDATION sample (test data are not used);
>   2. (Q2) joint gradient optimization (trainable shape parameter);
>   3. practicality criterion: whether the estimate lies in the tolerance window of round 1;
>   4. estimation cost versus gain;
>   5. failure modes: targets without a true parameter.

Printed rules of the former script (kept): all targets are normalised to ||f||_inf = 1; the shape parameter is
chosen on the VALIDATION sample, test data take no part in the choice; a ratio is not computed when its
denominator is below the machine floor 1e-13 (A10), the table shows a dash; "range boundary" = lower / upper means
that the optimum lies outside the working range and the result is limited by the reparametrisation, not by the
data (a mandatory diagnostic).  Q2 converged = relative deviation of the final parameter < 5 %.

## `experiments/paper-ml/E8/scripts/run_e810_fixups.py` (lines 4-11)

> Refinements of the E8-E10 block following the validator's comments.
>
> Parts:
>   A. Correct E8 aggregates (true median instead of the upper central value).
>   B. H1 from E10 with MULTIPLE seeds: median and spread (previously a single run).
>   C. Evaluation grid for E9(D): dependence of absolute values on n_eval.
>   D. Boundary-layer steepness scan e^{-k(u+1)}, k = 2..64 (refines the E9(C) conclusion).
>   E. Reparametrization cost: gradient decay near a range boundary.

Part B needs `run_e10_anomaly.py`, which is not in the repository: its stored rows are analysed (criterion 1)
but not recomputed.  Part D is empty in the stored run (`GRANT_Y1_ONLY=1`, year-2 targets skipped).

## Design (former code, unchanged)
- Shape range `ShapeRange()` = (1e-2, 3.0) in gamma h / kappa h; split seeds 20240201 + seed, seeds 11, 12, 13;
  n in {10, 20}.
- Q1 cases: sin(gamma u), gamma = 2..6; trig_full(4); sh(kappa u), kappa = 1.5, 2, 3; hyp_full(3).
  Scan: 40 points logspace over the range, two refinements of 9 points around the best (span max(0.25 v, 1e-3)).
- Q2 cases: sin(4), sin(2), sin(6), trig_full(4), sinh(3), sinh(1.5); starts gamma h in {0.3, 0.8, 1.5, 2.5};
  Adam lr 1e-2, 3000 epochs, KAN [1, 1] without base, coefficients N(0, 0.1^2); data x ~ U[0, 1] (seed
  20240101, 1000 train, 2000 test), u = 2x - 1.  LEGACY: reported rmse = minimum of the TEST error over the
  log points (every 25 epochs and the last).
- Practicality: median of the three Q1 estimates; least-squares ceilings (4001 fit, 20011 eval points) of B, of
  the family at the estimate and at the true parameter.
- Failure modes: two_freq(4) / mixed / runge with T, mixed / runge with H, poly with T; one split (seed 20240201).

## Reported in the manuscript (`papers/grant-kan/paper-ml`, sec6-r1-bspline.tex:63-88, sec3b-shape.tex:15)
Q1 median deviation 1.91 % (true median, part A; not the 2.35 % printed in E8-shape.txt), max 2.84 %;
practicality gain 17.3-742, median 27.6; Q2 converged 59/144 (T 55/96, H 4/48).  Machine-readable in
`results/analysis.json` -> `statements`.
