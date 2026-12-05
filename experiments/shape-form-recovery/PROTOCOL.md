# shape-form-recovery (former ES2 + ES4 + A-37 xcheck, experiments/kan2)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Protocol: former frozen plans `archive/docs/kan2/plans/experiment-plan-ES2.md` (+ `-p2.md`, amendments
A-20..A-23) and `experiment-plan-ES4.md` (amendment A-21); reports `archive/docs/kan2/reports/results-ES2-ES4.md`
(+ `-p2`..`-p5`; the pre-A21 report `results-ES2-ES4.pre-A21.md` is withdrawn and is not a reference).
Cross-check A-37: docstrings of `experiments/kan2/scripts/xcheck_vika.py`, `xcheck_vika_p2.py`.

Hypotheses (in English translation from the plans):
- H-ES2 (p2): "At n=4, K≥200, σ≤0.02 the scheme gives 'recovered' for at least 4 of 5 seeds for each of the
  7 targets, s2b and dir are PARITY; STLSQ at the same resolution is worse (LOSS for STLSQ) in E_test and the fraction of correct
  classes. Refuted if the fraction is <4/5 for at least two targets at these K,σ, or STLSQ gives PARITY/WIN. Secondary
  prediction: as n grows (8; diagnostic 16), e_θ grows".
- H-ES4: "(i) For f1 and ET, the S4-a slope in E0 is ∈[0.8,1.2] at δ∈[1 %,5 %]; (ii) regime 3 with μ∈{1,100}, σ≤0.01
  gives e_θ<1 % and PARITY with regime 1 in E; (iii) regime 2 (coarse-grid estimation, u∉V for f2) gives e_θ>1 % and
  LOSS in E for f2 at σ=0.01; (iv) the negative control is biased: e_θ>10 % in at least one f2 configuration.
  Refuted by violating any of (i)–(iv) in the medians".

Verdicts (stored, reference = A-22 summary `raw/ES24-summary-A22.txt`): H-ES2 s2b REF, dir REF (7/7 targets <4/5);
STLSQ grid-coarse vs dir {'LOSS': 3, 'WIN': 13, 'n/a': 11, 'PARITY': 15} -> REF; oracle upper bound, no verdict;
H-ES4 (i) holds (12 E0 slopes in [0.984, 1.016]), (ii) 8/20, (iii) 3/4, (iv) false.
xcheck: verdict counts per scan in analysis.json (`xcheck_verdicts`).
No new hypotheses are introduced by the migration.
