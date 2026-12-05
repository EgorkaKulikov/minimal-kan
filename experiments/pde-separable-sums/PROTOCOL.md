# pde-separable-sums (former ES5, experiments/kan2)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Protocol: former frozen plans `archive/docs/kan2/plans/experiment-plan-ES5.md` and revisions
`experiment-plan-ES5-p2.md`, `-p3.md`, `-p4.md` (referenced by the docstrings of `experiments/kan2/scripts/run_es5.py`,
`es5_train.py`, `summarize_es5.py`); reports `archive/docs/kan2/reports/results-ES5*.md`; reproducibility notes
`docs/kan2/reproducibility/reproducibility-notes-ES5.md`.

Design (from the former scripts): model PDEs with separable exact solutions u = sum_r f_r(x) g_r(y) --
P1 heat (k = 1, 2, 3), P2 Helmholtz (m = 1, 2, 4), P3 boundary layer (eps = 0.1, 0.05, 0.02), P4 Stokes layer
(omega = 8; 2 and 32 deterministic only); network [2, 2R, 1]: first-layer edges on the generating spaces of the
exact factors (A3-spec) vs the same network with B-edges (A3-B), cubic B-spline KAN (KAN-cub) and an MLP of equal
size; 8 coefficients per edge; MSE on 2000 random points (data seed 12345), Adam 3000 steps lr 1e-3 then exactly 25
LBFGS step calls (budget x2: 6000 + 50 on P1 k=1 and P2 m=1); init N(0, 0.1^2), seeds 0-9; error E = relative L2 on
the 101x101 grid. Deterministic part: S6-a start points A3-spec(i), A3-B(i) and A1-lsq (additive class).

Hypotheses (in English translation, `experiment-plan-ES5-p2.md`):
- H-ES5.1 (verification, ml-rule 20): A3-spec (i) without training gives $E_\infty\le10^{-12}$ in all 12 configurations; refuted by one cell.
- Comparison rule (H-ES5.2, H-ES5.3): outcome A-4 uses the median of paired ratios over seeds, not the ratio of medians. A pair is valid if neither side fails (A-17) and the errors are not both $<10^{-13}$; if one is below the threshold, the ratio is not computed (ml-rule 7), its sign is determined, and the pair is ranked as $+\infty$ (candidate below threshold) or $0$ (reference below threshold) for the median. Sign test: among $n$ valid pairs, better in $\ge k(n)$, $k=6,7,8,9,9$ for $n=6,\dots,10$ (one-sided $p\le1/64$). A configuration with $n<6$ is "undetermined"; pairs with one failed side are reported separately.
- H-ES5.2: A3-spec (ii) versus A3-B on P1, P2, P4 (9 configurations); WIN means median $E_{\rm B}/E_{\rm spec}\ge2$ and the sign test favors A3-spec. Testable with $\ge3$ determined configurations; otherwise "undetermined". Supported by WIN in every determined configuration; refuted by one determined PARITY/LOSS or REFUSAL(A3-spec) in any of the 9; REFUSAL(A3-B) excludes the configuration.
- H-ES5.3: A1 versus A3-spec (ii) gives LOSS (median $E_{\rm spec}/E_{\rm A1}\le1/2$ and the sign test favors A3-spec) on P1 $k=1$, P2 $m=1$, P3 (all $\varepsilon$) -- 5 configurations. Supported by LOSS in all 5; refuted by one PARITY/WIN or REFUSAL(A3-spec) (A-17); otherwise "undetermined".

Verdicts (stored, `experiments/kan2/raw/ES5-summary.txt`): «max E_inf=3.46e-15; H-ES5.1 (E_inf<=1e-12, 12 cfg):
CONFIRMED»; «H-ES5.2 determined=7 verdict: REFUTED» (6 WIN, 1 PARITY: P2 m=1); «H-ES5.3 verdict: CONFIRMED».
No new hypotheses are introduced by the migration.
