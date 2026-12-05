# ep-et-transfer (former T-ML-8): transfer of the T / H results to the families EP and ET

This experiment was declared and frozen before its full run (2026-10-21) under the ID **T-ML-8** (r3).
The binding protocol is an author's working protocol (not published; written in Russian before the run); this page only points to it and restates the declared design in one place.
Nothing here amends the protocol.

## Binding files (later amends earlier)
- `T-ML-8.md` (r3) -- question, region, targets, RQ1-RQ5 criteria, statistics, aggregation;
  `T-ML-8.dead-ends.md` -- closed routes;
- `README-p5.md`, amendment **P-A** (after the pilot): the reported point of a run is the state with the
  minimal TRAINING loss over the run ("best up to epoch k" instead of "at epoch k"), equally for all methods;
- `README-p6.md`, `README-p7.md` -- status only (budget, "ready / full run in progress"), no change of design;
- outcome rule of sign comparisons: the README of the paper-ml protocols (`README.md` and its p-amendments).

## Question (T-ML-8 r3)
Do the criteria K1-K5, K7, K9 established for the families T and H transfer to
EP = (1, e^{-pt}, e^{-qt}) and ET = (1, e^{-mu t} cos gamma t, e^{-mu t} sin gamma t) (uniform grid, t in [-1, 1])?
Region (before the run): |lambda| h <= 2 for every n. Reference shapes s*: EP (p, q) = (1, 3);
ET (mu, gamma) = (1, 1.4), gamma (b - a) = 2.8 < pi. Two-parameter detuning s = (1 + delta) s*.

Targets (in t, then normalised to sup-norm 1): f_EP = 0.3 + e^{-t} - 0.6 e^{-3t}; f_ET = e^{-t} sin(1.4t + 0.4);
their detunings; controls runge 1 / (1 + 25 t^2) and mixed 0.4 t^2 + sin(4t + 4) + 0.3 sinh 3t.

## Declared criteria (quoted in substance)
- **RQ1.** (K1) f in V_phi: least squares and training reach <= 1e-12 for n in {5, 10, 20, 40} (verification).
  (K2) delta in +-{1, 2, 5, 10} %, n = 20: slope of log E over log |delta| in [0.9, 1.1]; order in h -- LSQ slope
  over n in {10, 20, 40} at delta = +5 %, within [min - 0.2, max + 0.2] of the orders of T, H on their own
  detunings in the same run. (K3) n_eps for eps in {1e-4, 1e-6}, n in {5, 10, 20, 40, 80}:
  n_eps(phi*) <= n_eps(B) -- descriptive (<= 4 cells, no test); window G(delta) measured.
  Control: Chebyshev with the same number of coefficients (n + 2) on every RQ1 target.
- **RQ2 (K4), n = 20.** Two-stage estimate on a 16 x 16 grid (EP: log grid p in [0.25, 4], q in [0.5, 8], p < q;
  ET: mu in [0.1, 3] x gamma in [0.1, 1.55]); LSQ per candidate, selection by validation 200 of 1000, then
  training. Criterion: deviation <= one grid step, G > 1 in >= 80 % of (target x seed).
- **RQ3 (K5).** L = 1, sep2d_et and comp2d_et: spread of the variants <= 1.001 at n = 10.
- **RQ4 (K7).** add2d_tet: per-input families (T, ET) against the best common family; cells n in {5, 10, 20, 40},
  value = median over seeds 1-5; 4 cells -- descriptive.
- **RQ5 (K9).** Epoch overhead (timing, 40 replicas, outside the parallel batch), cond Gamma at n = 10, 40.
  The timing part is not reproduced by this migration (timing is not compared, MIGRATION.md).

Training: L = 1, Adam, lr = 1e-2, full batch, float64, n_train 1000, n_test 2000; stop at tolerance 1e-12 or
20000 epochs, doubling to 40000 for seeds 1-2. Seeds 1-5. Threshold criteria of RQ1-RQ3 are descriptive,
declared before the run; values < 1e-13 -- no ratios.
Aggregation per RQ: "transfers" (all criteria) / "partially" (>= 1) / "does not transfer"; no overall verdict.

## As run (published)
`config.yaml` reproduces the published runs: full (490 jobs + LSQ part) and declared controls (280 jobs + LSQ
part); provenance in `historical external manuscript source (not included)/T-ML-8/PROVENANCE.md`. The protocol text says "stop at tolerance 1e-12"
without naming the split; the published code (former `gk_harness.train_tol`, `metric="test"` by default)
stopped on the **test** RMSE: 118 of 460 full runs and 62 of 280 controls ended by that rule. The migration
keeps this (`legacy_stop_on_test: true`) only to reproduce the published numbers.

## Future runs (recommendation of the migration, not part of the frozen protocol)
New runs of this design must stop on **validation** data (`stop.metric: val`, a validation split carved from
the training points), never on test data; the bench refuses `metric: test` unless `legacy_stop_on_test: true`
is set. Results of such runs are a new experiment version and are not compared with the published numbers
row by row.
