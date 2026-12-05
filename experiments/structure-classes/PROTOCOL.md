# structure-classes (former E16): structural classes of targets

E16 was run in the first study of the minimal-spline layer and re-run on the published code (rerun2,
2026-10-23, `historical external manuscript source (not included)/E16/raw/PROVENANCE-rerun2-E16-structure.json`, `PROVENANCE-rerun2-E16-l2.json`). It has
no separate frozen protocol file among the author's working protocols (not published); its design is the docstrings and code of the
former scripts `historical external manuscript source (not included)/E16/scripts/run_e16_structure.py` and `run_e16_l2_seeds.py` with the shared helpers
`historical external manuscript source (not included)/common/common_e56.py`; the tables come from `historical external manuscript source (not included)/E16/scripts/make_tables_e16.py`, and its
role is in `docs/reproduce-paper-ml.md` (row E16: "structural classes of targets; two layers on more seeds").
This page restates that design; it adds no hypotheses.

## Question (docstring of run_e16_structure.py)
Bring the structural classes of targets into one table (completeness of the taxonomy of the application):
polynomial, harmonic, exponential and mixed components; additive, separable and compositional structure. The
protocol deliberately coincides with the E5-E6 block (n = 10, Adam, lr = 1e-2, 1200 epochs, seeds 1..3, metric:
best error reached on an independent sample) so that the numbers are comparable. All targets are normalised to
||f||_inf = 1 (otherwise the amplitude of the target, not the basis, would be measured).

## Targets (former TARGETS_E16, presentation order)
add2d_poly (polynomial, additive), mixed1d (mixed components, 1-D), mix2d_three (mixed components, 2-D:
0.4 u_1^2 + sin(8 x_1) + 0.3 sh(3 u_2), no single matched generating space), sep2d_harm, sep2d_exp (separable),
comp2d_harm, comp2d_exp (compositional), comp2d_poly ((u_1 + u_2)/2)^2 -- control: the outer function lies in
span{1, u, u^2}, so at L = 2 the polynomial basis must separate, otherwise the negative conclusion about
compositional targets cannot be attributed to composition as such. mix2d_three and comp2d_poly were local to the
former script; here they are registered in the suite (`e:mix2d_three`, `e:comp2d_poly`). mixed1d is normalised
on the probe of `common_e56` (registered as `e:mixed1d_md`; the E0 target `e:mixed1d` uses another probe).

## Parts of run_e16_structure.py
- Part 0: amplitudes of the targets (normalisation).
- Part 1: L = 1 ceiling without training -- the output of a KAN [d, 1] is linear in all coefficients, joint
  least squares (gelsd) as in E5. kind 'exact-L1': one layer represents the structure, the ceiling of the task;
  'arch-L1': the ceiling of the one-layer architecture, not of the task.
- Part 2: re-check of the E5 ceilings (REFERENCE_CEILING): a fresh value deviating by more than 5 % is listed;
  both values below 1e-13 count as the machine floor.
- Part 3: training of all variants (B, T(g=4)*, T(g=8), H(k=3)*, H(k=1.5), cubic B-spline of equal budget) at
  L = 1 on all targets and at L = 2 (widths [d, 2, 1]) on the targets one layer cannot represent (TARGETS_L2:
  sep2d_harm, sep2d_exp, comp2d_harm, comp2d_exp, comp2d_poly); no base term; median over seeds 1, 2, 3.
- Part 4: spread = max over variants / min over variants (floor 1e-13); a value near 1 means the error is set
  by the architecture, not by the basis.

## run_e16_l2_seeds.py (defect D-16-1)
In the first E16 run the L = 2 rows used three seeds and one median; the spread within one basis variant at
L = 2 exceeds the spread between variants, so such a median reproduces the choice of seeds. The same L = 2
measurement (protocol, grid, normalisation, widths unchanged; only the seeds changed) on seeds 1..10, reported
as median with min-max and the inclusive interquartile range. Variants are 'distinguishable' if the spread
between the medians exceeds the largest spread within a variant. At L >= 2 the network is nonlinear in the
coefficients, there is no ceiling, and the values characterise the pair "basis + optimisation procedure".

## Tables (make_tables_e16.py)
tab:e16-structure (ceiling and training, L = 2 rows from the 10-seed medians), tab:e16-mixed (mixed1d,
mix2d_three), tab:e16-l2 (10 seeds: median and min-max).

Status of all quantities: numerical observations (not theorems).

## Future runs
The training error is selected on test data: the reported value is the best TEST RMSE over the checks every
25 epochs (former `run_training`; config `task_params.legacy_stop_on_test: true`). This is kept only to
reproduce the published numbers; without the flag `train_best` selects the state on a validation split and
evaluates the test data once, at the selected state. A new run should drop the flag.
