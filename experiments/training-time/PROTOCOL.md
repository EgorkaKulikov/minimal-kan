# Protocol: training-time (former E14)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

There is no separate protocol file for E14 among the author's working protocols (not published). The former script
`experiments/paper-ml/E14/scripts/run_e14_timing.py` says the plan was an internal document written before the
runs ("Plan: [internal document] (written before the runs)", docstring line 6). This file quotes the script
docstrings in English translation. It adds no hypotheses.

## What is measured (docstring, lines 8–14)

> M1  time for one training epoch (forward + backward + optimizer step);
> M2  time and epochs to tolerance eps in {1e-3,1e-5,1e-7};
> M3  basis construction time (one-off cost), separate from training.

## Built-in control B_ctrl (docstring, lines 16–26)

> Defect D-13-3 (experiment E3): variation in relative overhead between INDEPENDENT runs is comparable to
> the effect itself; the control "B versus a second instance of B", whose true eta is zero by construction,
> reached absolute values up to 0.233. Therefore E3 quantities were not included in the manuscript.
>
> Here the control is built into the design: B_ctrl is a second independent instance of the polynomial parametrization,
> passing through the entire measurement pipeline alongside the others. Observed |eta_ctrl| is the method's RESOLUTION:
> an effect not exceeding it by a margin is declared indistinguishable.

## Common conditions (A7) (docstring, lines 28–36)

> float64, CPU, full batch, identical data and seeds, Adam step size 1e-2, parameter budget n+2 per edge for
> all parametrizations. Within a replicate, parametrizations are traversed in round-robin order, so thermal drift affects
> all equally. Expensive runtime assertions are disabled: they are outside the measured operation and do not change the numerical
> result.
>
> The run must be ISOLATED, without parallel load.

## Design constants (script lines 68–84)

M1: `R_REPLICATES = 40` independent replicates, `EPOCH_BLOCK = 100` epochs in the timed block,
`WARMUP_EPOCHS = 20` discarded warm-up epochs, `N_VALUES = (10, 20, 40)`. M2: `N_TOL = 20`,
`EPS_LEVELS = (1e-3, 1e-5, 1e-7)` ("same levels as in table-E2-nodes.tex"), `MAX_EPOCHS = 60000`,
`CHECK_EVERY = 50`. M3: `BUILD_REPEATS = 30` (after 3 untimed builds). Family order
`FAMILIES = ("B", "T", "H", "cheb", "B_ctrl")`: "the control comes last so it is not systematically
in a more favorable thermal position than B". Shape parameters: `GAMMA_BASIS = 4`, `KAPPA_BASIS = 3`,
"the same as in the main experiments of the paper … so the measurement concerns the same configuration in which accuracy
was measured" (`basis_cfg`). Targets: M1 `harm1d`; M2 `harm1d` ("$\sin 8x$ (matched to T)") and `poly1d`
("$1+u/2-4u^2/5$ (matched to B)"), both normalised to sup|f| = 1.

## Replicates and order (`m1_replicate`, lines 168–181)

> Models and optimizers are created AFRESH: otherwise replicates would share warmed caches and Adam state and would not be
> independent. … The traversal order is CYCLICALLY SHIFTED by replicate number, so each parametrization
> occupies each position equally often.

## Decision rule (`sign_test`, lines 146–153; `m1` output)

> The sign test … is applied to the PAIRED difference eta_G - eta_ctrl in the same replicates. Unlike
> comparing the mean with 3SE, it assumes neither an estimated variance nor normality, so the verdict is stable between
> runs: when the effect is of the order of the control-noise standard deviation, the 3SE threshold can reverse the verdict.

> (the verdict on the sign uses the sign test; cellwise comparison of the mean with 3SE is not used because it
> is unstable between runs)

Note (from the stored runs, not from the plan): the first run (c61f005) printed the 3SE verdict ("DISTINGUISHABLE") and
stored no `sign` field. The sign-test rule above was added to the script before rerun2. The analysis here applies
the sign test to every stored run. The level `alpha = 0.05` is the analysis default; the script fixes no level.

## Time to tolerance (`m2_run`, lines 271–277; `m2`, lines 323–325)

> Tolerance is reached at the first check at which RMSE on the INDEPENDENT test sample first becomes
> no greater than eps. Check time is EXCLUDED FROM THE MEASUREMENT: it is monitoring overhead, not training.

> A "—" in a row means the tolerance was not reached; if it is below the E0 ceiling at this n, it is UNREACHABLE at this n (D-14-2).

## Run record

rerun2 ran E14 twice: first with `OMP/MKL/VECLIB_NUM_THREADS=1`, which the driver
`archive/experiments/rerun2/run_rerun2.sh:44` declared primary ("OMP=1 (primary, as rerun 1)"), then with the
default threads (6, as in c61f005). See `MIGRATION.md` for which run the stored table and the manuscript use.
