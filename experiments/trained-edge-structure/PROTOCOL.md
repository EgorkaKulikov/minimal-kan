# trained-edge-structure (former T-ML-3): structure of sep / comp targets in the trained first-layer edges

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

This experiment was declared under the ID **T-ML-3** (r3, amended r5 -> r7 before the pilot P-5). The binding
protocol is an author's working protocol (not published; written in Russian before the run); this page only
points to it and restates the declared design in one place. Nothing here amends the protocol.

## Binding files (later amends earlier)
- `T-ML-3.md` (r3) -- question, targets, foreign set F, measure D, hypothesis H3 / H3b, architectures, families;
  `T-ML-3.dead-ends.md` -- closed routes;
- `T-ML-3-p5.md`, `T-ML-3-p5-pilot.md`, `T-ML-3-p5-ladder.md` (r5) -- setup with the second layer B, pilot P-5,
  admission ladder L1 / L2 / L3;
- `T-ML-3-p6.md`, `T-ML-3-p6b.md` (r6) -- init B1 (N(0, 0.3^2), no projection), doubling M5, learning criterion
  and E_floor M3 / M4, verdict M2, seeds M6, budget;
- `T-ML-3-p7.md` (r7) -- N1 cell threshold >= 6/10, N2 scale of the initial edge function (stop rule pending the
  human decision), N3 pairs excluded by E_floor;
- decision of the author 2026-10-21 (an internal historical rule-conflict record, variant (b)): init
  `random-scaled`, first-layer sigma_phi = sigma_0 / s_phi (code `historical external manuscript source (not included)/T-ML-3/tml3_p6.py`, docstring);
- LBFGS-fix 2026-10-21 (commit d1f74ea): LBFGS tolerances set to zero (the old 1e-14 / 1e-16 stopped LBFGS after
  one evaluation at |g|^2 ~ 1e-18); the L1-scaled pilot ran before the fix, L2 / L3 after it.

## Declared design (quoted in substance)
- **Question** (r3): do the first-layer edges coincide, up to an affine map, with the components of the target:
  sep f = f1(t1) f2(t2), comp f = F(f1(t1) + f2(t2))?
- **Targets** (t in [-1, 1]^2, sup-norm 1): sep2d_harm, comp2d_harm, sep2d_harm3, sep2d_exp, comp2d_exp,
  sep2d_et; the pilot uses sep2d_harm3, comp2d_harm, sep2d_et (the other three: T-ML-3-rest).
- **Measure** (r3): D(g, f) = min_{a,b} ||g - a - b f||_2 / ||g - mean g||_2 on 2000 uniform points;
  D_own = min(D(g, f_p), D(g, ln f_p)) (ln only where f_p > 0); D_for = min over F' (F without the own component
  and its affine copies). Significant edge: ||g - mean g||_inf > 1e-3. pi = share of significant first-layer
  edges with D_own <= 0.1 D_for. argmin_F is never reported as a recovered formula (boundary G2).
- **Setup** (r5 / r6): [2, w, 1], w in {2, 5}; first layer = the varied family on [-1, 1], n1 = 20 (B, T, H, EP,
  ET; s* on the target of its own family, otherwise reference shapes; controls Chebyshev n1 + 2, cubic B
  n1 + 3, rule 11); second layer always quadratic B, n2 = 20 on [-3, 3]; Adam 1e-2 -> 1e-4 cosine over 20000
  epochs + LBFGS <= 500 iterations; reported point = minimal training RMSE (P-A).
- **Learned** (r6): RMSE_test <= 1e-3 at the reported point and second-layer clip share <= 1 % on the training data.
- **E_floor** (M4): least squares of a * (own components) in the first layer, of the target in the second;
  min over a in {0.5, 1, 1.5} with |hidden| <= 3; pairs with E_floor > 3e-4 leave the admission only (N3).
- **Admission** (r5 ladder, r6 M3, pilot reading of `analyse_ladder.py`): a target is admitted at a stage if
  >= 80 % of its runs learned and no cell (width, variant) is "not training" (pilot: 0 of 2 learned). Stages:
  L1 one start, L2 best of starts s, s+100, s+200 by training RMSE, L3 = L2 on width 5 only. H3 is analysed
  only on admitted targets (>= 2 admitted targets needed).
- **Pilot outcome (published)**: 0 of 3 targets admitted at L1, L2 and L3 (`historical external manuscript source (not included)/T-ML-3/raw/
  ladder-analysis.json`); H3 not reached. With T-ML-3-rest: 0 of 6.

## Stored runs ported here (batches of the task `synthetic-jobs`, protocol `tml3`)
`floor` (21 rows), `L1-scaled` (84), `L2-scaled` (84), `L3-equiv` (42 = the width-5 rows of L2), `L3-scaled`
(4 of 42, the direct L3 run was stopped and replaced by L3-equiv), `L1-variant-a` (44 of 84, variant (a) control
before the author's decision), `r3-pilot` (14, superseded r3 setup). Only L1-scaled, L2-scaled and L3-equiv enter
the admission analysis (the former `analyse_ladder.py` call of `tools/reproduce_paper.py`).
