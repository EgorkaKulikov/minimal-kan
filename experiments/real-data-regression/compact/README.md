# Compact additive generator selection on real regression mirrors

## Status and scope
Exploratory pilot followed by a prospectively locked reserved-group evaluation on BOTH existing CSV mirrors. No source-library or manuscript modifications. Original UCI archives could not be fetched in the local environment; mirror identity is not yet verified. The local source snapshot was faa4ad215; main 914d6658 differs only in documentation. This is evidence on the pinned mirrors, not a claim of universal superiority or SOTA.

- Pilot: corrected 283 Concrete rows only, two grouped five-fold splits, 600 outer evaluations across all sizes, arms, preprocessing and penalties. [Protocol](pilot/PROTOCOL.md), [all metrics](pilot/pilot_metrics.csv), [summary](pilot/pilot_summary.json). Initial execution interrupted after 29/30 blocks, without test evaluation; two seed-specific runs preserve the same scientific protocol. Original and execution code/checksums and interruption log retained. Full raw archive (including candidate coefficients, selections, partial attempt and inputs) distributed separately: mini_kan_compact_pilot_raw.zip, SHA256 7b5f924d945a286045f23ee205206720c139132666f8f81a4538e6cf1e8061a0, 138718181 bytes; CRC test passed. Pilot max native forward difference 1.5544e-15 and SVD prediction difference 8.461e-11.
- Reserve: Concrete 704 and CCPP 7178 rows, one grouped outer five-fold / inner three-fold scheme. [Frozen protocol](PROTOCOL_RESERVE.md). [Pre-test seal](https://github.com/EgorkaKulikov/minimal-kan/commit/ab6d553eaf1cfeeaee4f2aaaa1daab48d0f998a4) contains all ten selection records, including all candidate validation paths and selected coefficients. Neither pilot nor quarantined groups enter this stage. The solver acceleration was checked against the original first Concrete fold before proceeding ([parity](reserve_selected/fast_parity.json)): 9387 CV scores, max difference 8.43e-11, identical selected coefficients/configurations, zero fallback. All 300 outer evaluations and all 10 cells retained.

## Median test RMSE across five outer folds
Concrete MPa; CCPP MW. Positive paired improvement means independent is better. Pooled improvement uses observation-weighted outer squared errors, not median RMSE. Folds overlap in training, so win counts are descriptive, not independent trials or a sign test.

| Dataset | n | Penalty | Inputs | B2 | Common | Independent | Trig common | Trig grid | Trig refined | Independent vs common wins | Paired median improvement vs common | Pooled improvement vs common |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| concrete | 2 | jump | raw | 7.9924 | 7.3603 | 7.4571 | 7.9926 | 7.9634 | 7.9635 | 1/5 | -0.456% | -0.582% |
| concrete | 2 | ridge | raw | 7.9328 | 7.2705 | 7.5189 | 7.9332 | 7.9220 | 7.9149 | 1/5 | -3.416% | -2.176% |
| concrete | 2 | jump | log_age | 7.3316 | 7.4493 | 7.3090 | 7.3313 | 7.2678 | 7.2398 | 5/5 | 1.883% | 1.907% |
| concrete | 3 | jump | raw | 7.7971 | 7.2959 | 7.1938 | 7.7970 | 7.8573 | 7.8443 | 5/5 | 1.547% | 1.672% |
| concrete | 3 | ridge | raw | 7.2193 | 7.0712 | 7.1216 | 7.2197 | 7.4094 | 7.4091 | 3/5 | 0.722% | 0.151% |
| concrete | 3 | jump | log_age | 7.2612 | 7.4947 | 7.3825 | 7.2608 | 7.2248 | 7.2027 | 4/5 | 1.497% | 2.961% |
| ccpp | 2 | jump | raw | 4.3268 | 4.2903 | 4.2895 | 4.2962 | 4.2910 | 4.2925 | 5/5 | 0.103% | 0.092% |
| ccpp | 2 | ridge | raw | 4.3268 | 4.2903 | 4.2894 | 4.2961 | 4.2909 | 4.2924 | 5/5 | 0.101% | 0.092% |
| ccpp | 3 | jump | raw | 4.2738 | 4.2736 | 4.2634 | 4.2738 | 4.2738 | 4.2738 | 4/5 | 0.037% | 0.055% |
| ccpp | 3 | ridge | raw | 4.2737 | 4.2735 | 4.2633 | 4.2737 | 4.2737 | 4.2737 | 4/5 | 0.039% | 0.055% |

## Interpretation
- Main positive regime: Concrete raw n=3 (40 stored spline coefficients), jump penalty, independent 5/5 vs common, 4/5 vs B2 and 4/5 vs continuously refined trig. Paired median improvements 1.55%, 4.99%, 2.39%; pooled improvements 1.67%, 3.38%, 2.67%. At n=2, common is better in 4/5 despite independent 5/5 vs B2 and refined trig. CCPP effects against common are <0.1% pooled: directionally favorable but practically tiny.
- Negative controls: log-age preprocessing improves B2 and reverses independent vs B2 on Concrete. Raw ridge can beat jump in pooled RMSE (not a demonstrated universal regularizer gain); independent vs common under ridge n=3 is only 3/5 and 0.15% pooled. Pilot finer grids show reversals; reserve evaluated only prospectively chosen n=2,3. Previous nonlinear pilot remains adverse, with capped optimization. No claim about multi-layer accuracy or a parameter-count reduction at a fixed accuracy threshold.
- Primary independent-vs-common contrasts were four predetermined cells: three favorable in pooled RMSE, one adverse. All secondary analyses reported, without selecting a winner after test. Equal spline coefficient counts do not equal search compute. For Concrete n=3 jump, across five folds B2 135, common 945, independent 7425 and refined trig 16065 inner solves; final refits extra. Trig refinement is validation-based coordinate search over frequency, not an exact implementation of original Tri-KAN optimization. No equal-runtime or equal-total-parameter claim. Discrete generator choices also constitute model complexity.

## Numerical validation
All 300 selected reserve models checked by independent augmented QR: max standardized prediction difference 1.892e-10. [Native basis fixture](reference/native_basis_fixture.json) matches all 84 grid/space combinations at 3640 rounded entries (eight input probes plus jump matrices) and native rank, partition of unity and nullspace checks. [Audit](pilot/native_basis_audit.json). Native KAN.forward also tested on four representative actual reserve selected states at six predetermined normalized inputs each ([fixture](reference/native_prediction_fixture.json), [audit](reference/native_prediction_audit.json)): max 1.34e-15. Not a full Python rerun of all 300 reserve model selections.

## Reproduction
Use a clean copy of the pinned mirrors in ../reference/mirror_ccpp.json and ../reference/concrete_groups_tol1.json (source URLs and prior indices), and Node with ES modules. Execute from compact/:
```sh
node reserve_fast.mjs fit concrete /path/to/concrete.csv ../reference/concrete_groups_tol1.json 0 - selected.json
node reserve_fast.mjs evaluate concrete /path/to/concrete.csv ../reference/concrete_groups_tol1.json 0 selected.json metrics.json
```
Repeat folds 0 through 4, and ccpp using ../reference/mirror_ccpp.json. For strict historical replay use reserve.mjs for Concrete fold 0, reserve_fast.mjs for remaining folds. Freeze all selections before evaluating any fold. The output files refuse overwriting. For local native audit from library checkout:
```sh
PYTHONPATH=src python experiments/real-data-regression/compact/pilot/native_basis_check.py experiments/real-data-regression/compact/reference/native_basis_fixture.json basis_audit.json
PYTHONPATH=src python experiments/real-data-regression/compact/pilot/native_prediction_check.py experiments/real-data-regression/compact/reference/native_prediction_fixture.json prediction_audit.json
```
Pilot: use corrected pilot CSVs train.csv, validation.csv, test.csv from full raw archive (or reconstruct using prior mirror indices); call pilot/run.py with --data, --out and --seed 720001 or 720002.

## Records
[Concrete all outer results](reference/concrete_reserve_results.json) | [CCPP all outer results](reference/ccpp_reserve_results.json) | [Complete per-cell and paired summary](reference/reserve_summary.json). All test data have now been assessed; further modifications require a new untouched dataset or genuinely new locked evaluation. The research records were merged in PR #14; original-data identity is still unverified. Merging the records does not remove this publication caveat. For the complete reviewer workflow (including saved-summary checks, all-fold replay, fresh nested fitting and exact pilot input reconstruction), see the [archived two-dataset reproduction guide](https://github.com/EgorkaKulikov/minimal-kan/blob/e79b9cf8ad426a3e2f3998140222f499082144c8/docs/reproduce-mskan.md#4-real-data-regression-compact-additive-follow-up).
