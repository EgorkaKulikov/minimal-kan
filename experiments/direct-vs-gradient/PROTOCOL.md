# direct-vs-gradient (former E13): direct least squares versus gradient training for one layer

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Source of the protocol: the plan written before the runs, `papers/new-kan1/experiments/experiment-plan-E13.md`
(historical internal validation record; status draft; not part of this repository), the docstrings of the former scripts
`historical external manuscript source (not included)/E13/scripts/run_e13_direct.py` and `run_e13_matched.py`, and the deviation recorded after the runs in
`papers/new-kan1/experiments/results-E13.md` §0. E13 has no file among the author's working protocols (not published; README-p8
lists it only among the rerun experiments). This page restates that design; it adds no hypotheses.

## Question (plan, "Statement to be tested")
A reviewer asked whether the minimal-spline layer is practically useful when the training budget hides the
differences between parametrisations. The question assumes that the coefficients must be found by gradient
training. For L = 1 the network output is linear in all coefficients, so they are the solution of one linear
least-squares problem; E_0 is then not only a ceiling but the result of a cheaper procedure. Checked by
measured time, not by argument.

## Hypotheses (plan, English translation, with substance unchanged)
- H-A (main). For L = 1 on an additive target the direct least-squares solve gives an error not worse than
  gradient training at a much smaller time; training reaches the level of the direct solve only with a budget
  orders of magnitude larger, or not at all.
- H-B (symmetry). The time gain is a property of linearity, not of matching: it should appear alike on the
  matched, mismatched and outside targets. If the direct solve loses on one of them, that is a result.
- H-C (limit). For L >= 2 the composition is not linear in all coefficients at once, so the direct solve does
  not apply.
- H-D (base term). With a trainable w_b the output stays linear in (c, w_b) and the direct solve still applies.

## Design (as run)
- Layer L = 1, width 2 -> 1, d(n + 2) coefficients in every procedure; [-1, 1], uniform grid, float64, CPU.
  n in {10, 20, 40}. Data: 1000 training and 2000 test points uniform on [-1, 1]^2 from one generator seeded
  20240101 (training drawn first). Test RMSE.
- (a) Direct solve: design [A_1 | A_2] (rank deficiency d - 1 by construction: the constant lies in every edge
  space), `torch.linalg.lstsq(driver="gelsd")` (minimum-norm solution); 5 timing repeats (design + solve),
  median and max/min spread; cond2 of the design in the main run.
- (b) Adam, lr 1e-2, full batch, budgets 1e3, 3e3, 1e4, 3e4, 6e4 epochs. (c) LBFGS, lr 1, max_iter 20,
  history 50, strong Wolfe, budgets 1e2, 3e2, 1e3 steps. Initial coefficients N(0, 0.1^2) from a generator seeded
  1; no base term. Every budget is a separate run from the same initial point.
- Targets and edges (main run, former `combos`): harm = (sin 8x_1 + cos 8x_2)/2 with T_4 ('matched' in the
  former run, see the deviation below), H_{3,3} ('mismatched'), B ('baseline'); runge =
  (1/(1 + 25x_1^2) + 1/(1 + 25x_2^2))/2 with T_4 ('outside-T') and B ('outside-B').
- Run 'matched' (former `run_e13_matched.py`): harm with the truly matched T_8; direct solve and Adam 1e3, 1e4,
  6e4, LBFGS 1e2, 1e3.
- H-C: a network [2, 1] and [2, 3, 1] with T_4 edges, n = 20, initial coefficients from seed 7; all coefficients
  scaled by 2 on 64 probe points; linear iff y(2c)/y(c) = 2 (deviation < 1e-10).
- H-D: direct solve of the design extended by silu(x_1), silu(x_2) (T_4, n = 10, 20, 40), compared with w_b = 0.

## Deviation recorded after the runs (results-E13.md §0, kept as is)
In the main run the row 'matched' is mislabelled: the target is in V_{T,8} per coordinate, while the run used
gamma = 4 (detuned by a factor 2). The run was not rewritten: the gamma = 4 row is kept as a further detuned
mode ('detuned' in the table) and the truly matched configuration was run separately (run 'matched').
The plan was not edited.

## Criteria of interpretation (fixed before the runs)
1. H-A supported if at every n the median time of the direct solve is at least 10 times smaller than the time
   of Adam to a comparable error, and the direct error is not worse than the best error reached by training.
2. H-A not supported if training reaches the direct level in comparable time at some n.
3. H-B supported if the time gain appears on all targets; its absence on one is reported as a separate result.
4. H-C supported if for L = 2 the scaling check rejects linearity.
5. H-D supported if with a trainable w_b the extended least-squares problem gives an error not worse than with
   w_b = 0 and stays linear.
6. "Not supported" is a legitimate outcome and is recorded without softening.

Speed-up column of the table (after validation round 1, results-E13.md §6a): the time of the cheapest training
run reaching the direct error within 5 % divided by the time of the direct solve; for the truly matched edge no
run gets there at any budget, and the ratio is taken to the largest Adam budget (marked with a star).

## Outcome rule in this directory
`analysis.yaml` (kind `direct-vs-grad`): speed-up at thresholds 1 %, 5 %, 10 %; criteria 1, 3, 4, 5 as booleans
(`verdicts`); table `tab:e13-direct`. Timings depend on the load of the machine (rerun2 validation: both ends of
the 5 % range move with load); the reproducible part is the errors and the choice of the procedure.
