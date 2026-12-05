# identity-cost-depth (former E5b): cost of the identity for non-polynomial spaces; depth as a factor

E5b was run in the first study of the minimal-spline layer and re-run on the published code (rerun2,
2026-10-23, `historical external manuscript source (not included)/E5b/raw/PROVENANCE-rerun2-E5b.json`). It has no separate frozen protocol file among the author's working protocols (not published); its design is the docstrings and code of the former scripts
`historical external manuscript source (not included)/E5b/scripts/run_e5b_identity.py` and `run_e5b_depth.py` with the shared helpers
`historical external manuscript source (not included)/common/common_e56.py`; the table comes from `historical external manuscript source (not included)/E5/scripts/make_tables_figures_e56.py`
(`table_e5b_identity`), and its role is in `docs/reproduce-paper-ml.md` (row E5b: "depth as a factor; identity
not in the T/H spaces"). This page restates that design; it adds no hypotheses.

## Question (docstrings of the former scripts)
Inner KAN edges often have to be close to the identity, and a non-polynomial space represents the identity
only approximately (L5a, `proven` in the former notes). The prediction: the advantage of a non-polynomial
parametrisation should weaken as the depth L grows. Amendment (design decision, mandatory): the identity is
approximated arbitrarily well, so the effect is a cost in the constant and in the number of nodes, not a
barrier; statements of impossibility are forbidden.

## Part 1 -- identity cost without training (run_e5b_identity.py)
- eps_rel = ||t - P t||_2 / ||t||_2 on [-1, 1], P the least-squares projector on S(X): gelsd on 8001 points,
  error on 20011 points (`identity_cost`). No optimisation, so it characterises the basis.
- Grid n = 5, 10, 20, 40, 80, 160; T with gamma = 2, 4, 6, 8, 12; H with kappa = 1.5, 3, 4.5; control B
  (minimal spline) and the cubic B-spline reference of equal budget (expected: machine zero).
- Two falsifiable predictions of L5d (status `conjecture`): decay in n, eps_rel = O(h^3); growth in gamma,
  eps_rel ~ gamma^2. Refutation criterion fixed in advance: if the cost does not decrease under refinement, the
  L5 explanation is untenable. Joint law eps_rel ~ C gamma^2 h^3 (C ~ 0.0099).
- Reported: the table, log-log slopes in h and in the shape parameter (points <= 1e-13 dropped), the constant
  C, and the smallest n of the grid reaching eps = 1e-3, 1e-4, 1e-5 for T_4, T_8, H_3.

## Part 2 -- depth as a factor (run_e5b_depth.py)
- Targets (normalised to sup = 1, as in E5): comp2d_harm (compositional, where a depth penalty is expected),
  sep2d_harm (separable), add2d_harm (additive control: depth not needed).
- Widths [d] + [2] * (L - 1) + [1], L = 1, 2, 3, 4 (inner width fixed at 2 so that only depth varies); n = 10;
  variants B, T_4*, H_3*.
- Two modes: w^b = 0 (condition of L5b: no residual SiLU term, otherwise the linear component takes the
  identity over and masks the effect) and w^b != 0 (SiLU term, xavier init); both run, the difference is
  informative.
- Lightened protocol (only sample sizes and epochs reduced, equally for all variants): Adam, lr 1e-2, 1200
  epochs, full batch, 1200 train / 3000 test points (data seed 20240101), coefficient init N(0, 0.1^2), seeds
  1, 2. Metric: best test RMSE over checks every 25 epochs (stable metric; Adam may drift away), median over the
  two seeds. The `--check` key of the former script (lightened vs full protocol) is not part of the stored run.
- Reported: medians per depth; G = E(B) / E(variant) per L (floor 1e-13); trend: G(L=4) < G(L=1)/1.5
  decreasing, > 1.5 G(L=1) increasing, otherwise constant.

Status of all quantities: numerical observations (not theorems).

## Future runs
The training error is selected on test data: the reported value is the best TEST RMSE over the checks every
25 epochs (former `run_training`; config `task_params.legacy_stop_on_test: true`). This is kept only to
reproduce the published numbers; without the flag `train_best` selects the state on a validation split and
evaluates the test data once, at the selected state. A new run should drop the flag.
