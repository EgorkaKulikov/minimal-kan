# trained-edge-structure-rest (former T-ML-3-rest): admission of the T-ML-3 targets outside the pilot

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

This run belongs to the experiment declared as **T-ML-3** (protocol of the pilot: `../trained-edge-structure/
PROTOCOL.md`; binding texts: the author's working protocols `T-ML-3*`, Russian, not published). Nothing here amends the
protocol; this page only records why the run exists and what it is.

## Why the run exists (quoted)
- `T-ML-3-p5-pilot.md`, decision 2: "For full-run targets absent from the pilot (sep2d_harm, sep2d_exp,
  comp2d_exp), use the pilot's class stage (sep → as in sep2d_harm3; comp → as in comp2d_harm); admission
  is checked in the full run by the same ≥ 80 % criterion, and unadmitted targets are excluded under the narrowing rule."
- `T-ML-3-p5-ladder.md`, "Narrowing the target classes": "If fewer than two targets are admitted, H3 is not evaluated, and the paper
  reports this negative result (with per-target and per-stage fractions)."
- The case "the pilot target of a class is admitted at no stage" is not covered by the protocol (validation
  `T-ML-3-VALIDATION.md`, item 4b). Rule conflict 2026-10-22 (historical internal validation record, not part of this repository),
  supervisor decision, variant (ii): ladder stage L2 as in the pilot (seeds 1-2, 3 starts, both widths, init
  variant (b) `random-scaled`, the same code and admission rule) on the three targets outside the pilot, before
  concluding "admitted < 2".

## Design (= pilot L2, other targets)
- Targets: sep2d_harm (own family T, gamma 4), sep2d_exp and comp2d_exp (own family H, kappa 3).
- Network [2, w, 1], w in {2, 5}; first layer B, T, H, EP, ET (n1 = 20), controls Chebyshev (n1 + 2) and cubic B
  (n1 + 3); second layer quadratic B, n2 = 20 on [-3, 3]; Adam 1e-2 -> 1e-4 cosine, 20000 epochs + LBFGS <= 500
  iterations (zero tolerances); reported point = minimal training RMSE; L2 = best of starts s, s+100, s+200 by
  training RMSE.
- E_floor (M4) per (target, variant); pairs with E_floor > 3e-4 leave the admission (N3).
- Learned: RMSE_test <= 1e-3, second-layer clip share <= 1 %, not diverged. Admission: >= 80 % learned over the
  non-excluded pairs and no cell "not training" (0 of 2); the proportional reading (< 0.6) is printed as well
  (`admission_rest.py`, same definitions as the role-12 recompute of the pilot).
- Former run: `historical external manuscript source (not included)/T-ML-3-rest/run_rest.sh` (byte copy of the pilot's `tml3_p6.py`, commit d1f74ea;
  torch_threads = 1; `historical external manuscript source (not included)/T-ML-3-rest/PROVENANCE.md`).

## Published outcome
0 of 3 targets admitted (sep2d_harm 2/20, sep2d_exp 9/28, comp2d_exp 15/28; 0 diverged; pairs sep2d_harm x {EP, H}
excluded by E_floor); with the pilot 0 of 6, so by the narrowing rule the negative outcome extends to the target
classes, H3 / H3b are not evaluated and the full T-ML-3 is not run (`historical external manuscript results (not included)/
T-ML-3-rest-verdict.md` (historical internal validation record, not part of this repository).
