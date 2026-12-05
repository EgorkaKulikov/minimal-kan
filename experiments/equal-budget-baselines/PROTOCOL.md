# equal-budget-baselines (former T-ML-10): equal-parameter baselines

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Frozen protocol: the author's working protocol `T-ML-10` (r3; not published) with the parts `T-ML-10-p2.md` (targets),
`T-ML-10-p3.md` (checks, lr slice, pilot, budget), `T-ML-10-p5.md` (amendments after the pilot), `T-ML-10-p6.md`,
`T-ML-10-p7.md` (RBF-KAN grid by architecture), `T-ML-10.dead-ends.md`, and the round notes `README-p5.md`
(amendment P-A), `README-p7.md` (check N5).  This page points to them and states what of the protocol has data;
it adds no hypotheses.

## Question (T-ML-10.md)
Compare phi-hat with the baselines pykan, efficient-kan, RBF-KAN, MLP, Chebyshev-KAN, Fourier-KAN and B at an equal
number of trainable parameters P.  A cell is (target x P), its value the median test RMSE over seeds;
r = E_base / E_phi-hat; outcomes by the rule of the README, equivalence band [0.8; 1.25].

**H10 (before the run), English translation from T-ML-10.md:** "(a) φ̂ wins in all 7 pairs; refuted by a loss to
any baseline. (b) expected equivalence with B; no sign predicted versus Chebyshev/Fourier (E9).
(v) secondary: 'difference not established' is expected (E16). The word 'supported' is not
applied to equivalence."

## What was run and is reproduced here
Only the parts below have stored data (`historical external manuscript source (not included)/T-ML-10/raw/`); the full run has none.

1. **Pilot = ranking check 2000 vs 10000 epochs** (T-ML-10-p3.md, "Pilot (P-4)"): cells a1 x P = 100 ([1,1])
   and comp2d_harm x P = 100 ([2,5,1]); all 8 methods x 16 configurations x selection seeds 101-103, training
   to 10000 epochs with RMSE_val recorded at 2000 and 10000 (768 jobs). Criterion (English translation): "for every
   method, the configuration selected at 2000, when evaluated at 10000, is no more than 10 % worse than the best in median RMSE_val.
   If **any** method violates the criterion, use selection cap 10000 **for all** and recalculate the budget. Stop at
   > 10 % NaN/divergence." The pilot ran on the code state before amendment P-A: the recorded RMSE is that
   of the state after exactly 2000 / 10000 epochs, the own edges start from N(0, 0.1^2) (B: N(0, (0.1 init)^2)),
   RBF-KAN without LayerNorm.
2. **Epoch timings** (T-ML-10-p3.md, "Timings"): per method and pilot cell, configuration 0, 300 epochs,
   sequentially, one thread (`raw/pilot_timings.json`) -- for the budget only.
3. **Check N5** (README-p7.md, "T-ML-10 (N5, addendum to T-ML-10-p6.md)"): RBF-KAN on comp2d_harm x P = 100 with
   the FastKAN LayerNorm on the second layer of [2,5,1] against the same RBF-KAN without it, 16 configurations
   (the pilot grid width x centres x base) x seeds 1-10, cap 10000, report point = minimal training loss
   (amendment P-A), slices best-up-to 2000 / 10000 (`raw/n5_rbf.jsonl`, 320 jobs).

The pilot outcome is recorded in T-ML-10-p5.md ("Selection cap", English translation): "in the pilot, ranking configurations by
RMSE_val at 2000 and 10000 epochs differs beyond the 10 % tolerance for B (9,1), φ̂ (9,6), and pykan (19,8)", hence cap
10000 for all methods in the full run.  The stored `pilot_summary.json` (reproduced here) has the criterion failing
in 14 of 16 (cell, method) pairs, passing only for mlp and rbf on comp2d_harm; the largest ratio is efficient-kan on
a1 (22.7), which p5 does not list -- the decision "cap 10000 for all" is the same either way.

## Not run (no data)
The full run of `historical external manuscript source (not included)/T-ML-10/scripts/run_full.py` -- stages select (72 cells x 8 methods x 16
configurations x seeds 101-103), refit (seeds 1-10), double (rule 12, cap 20000), lr slice -- and the r11 re-check
of RBF-KAN with the architecture-dependent grid (T-ML-10-p7.md, `check_n5_rbf.py --r11`, `n5_rbf_r11.jsonl`) have
no stored raw data in the repository. Status in T-ML-10-p6.md: "ready for the full run after the LayerNorm correction and
completion of the pilot (analyse_pilot.py)". This experiment therefore states no result about H10; its config plans
only the pilot, the timings and N5.

## Code
Former: `historical external manuscript source (not included)/T-ML-10/scripts/{run_pilot.py, analyse_pilot.py, check_n5_rbf.py}` on
`minimal_kan.bench.grant_bench.{methods, budget, targets10, train, edges_own, edges_ext}`.
Now: suite `bench/src/minimal_kan_bench/suites/baselines_e/` (task `equal-budget`, analysis kind
`equal-budget-pilot`); see `MIGRATION.md`.
