# Nonlinear six-edge MS-KAN: matched-fit-budget space-search experiment

Prospective follow-up to the earlier nonlinear, all-edge, knot-jump and coverage pilots. No changes to core library or previous experiments. This directory adds the reproducible final experiment and compact reference records. The protocol and source hashes were fixed before running the twenty new splits; this is a local prospective protocol, not external preregistration. All planned splits and all controls are retained. This is a study of one deliberately structured manufactured family with two parameter regimes, not a general benchmark suite.

## Main conclusions

At equal stored parameter count (72) and equal cap of 66 nonlinear optimization fits per enhanced model, independent adaptation of both hidden and output spaces improves test RMSE relative to adaptive-hidden/common-output and polynomial-hidden/independent-output controls. Reopening the output pair after the hidden sweep is **not** systematically better than spending the same fit budget on extra starts of the frozen pair. It changes the selected pair in only one of the 20 splits (441010, T2/H3 -> T4/H3), reducing RMSE from 0.0007554414 after the hidden sweep to 0.0001217240 (frozen-pair extra starts: 0.0006831506). Keep both search strategies in any manuscript; do not select a method based on test error and call it prespecified.

Median / maximum random-test RMSE, units 1e-3; coverage-selected knot-jump regularizer applied identically to all models:

| Model | Matched | Detuned |
|---|---:|---:|
| Adaptive hidden, common output, repeated selection | 2.290 / 4.220 | 1.456 / 1.630 |
| Polynomial hidden, independent output, repeated selection | 0.333 / 0.374 | 0.420 / 0.770 |
| All edges adaptive, repeated pair search | 0.154 / 0.432 | 0.122 / 0.348 |
| All edges adaptive, frozen pair extra starts | 0.080 / 0.406 | 0.115 / 0.683 |

Both all-edge variants beat the common-output control on every split (20/20). Repeated pair search beats the equal-cap polynomial-hidden control on 18/20 (8/10 matched and 10/10 detuned), with median paired RMSE reductions 53.57% and 71.24%; frozen-pair extra starts win 19/20, but do not perform the additional fixed-hidden linear screens. Repeated pair search vs frozen-pair extra starts: 2 wins / 2 ties / 6 losses matched, 1 / 2 / 7 detuned. Independent pair search's repeated stage has 125 additional screening ridge fits; the control has no such screens. Nonlinear evaluation counts and elapsed times are recorded, not assumed equal. 1435/3860 nonlinear fits terminated at the evaluation cap (status 0); no claim of global convergence. All 20 selected repeated-search models use output pair T4/H3; both all-edge variants have mixed hidden spaces on all 20 splits.

Coverage correction reduced the worst matched frozen-pair error from 3.512e-3 to 4.060e-4; only one split changed in that path. In the repeated-pair path there was one improvement and one small regression in the matched regime; no changes in detuned regime. Ordinary validation-only results and ridge controls are all retained. The correction is not a guarantee. The 201x201 labeled grid is used for evaluation only, and reveals localized errors even when average error is small. See `reference/results.csv` for all 1100 final evaluation records (including all controls, all failures, original and regularized paths), `reference/primary_selected.jsonl` for the 80 primary model states, and `reference/fit_counts.json` for per-split costs. `reference/audit_summary.json` records the independent audit maxima; `reference/raw_run_sha256.txt` identifies the original 180 raw JSON files. Full candidate and audit records can be regenerated using the commands below. Runtime fields in `results.json` differ across runs; byte equality across environments is not expected.

## Reproduce

Original experiments used minimal-kan revision ab9fc0e5e3c2880c2864d4679b486aedd22c1dd9; the source tree is unchanged in main revision 193519b54b2fc6e1da2c5f1499d4217d06a04783. Environment: Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0; CPU float64. From this directory:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c protocol.sha256
mkdir rerun
cp jobs.txt rerun/
while read regime seed; do
  python run.py --repo /path/to/minimal-kan --regime "$regime" --seed "$seed" --out "rerun/run_$seed"
done < jobs.txt
python audit_base.py --repo /path/to/minimal-kan --runs rerun --out rerun/base_audit.json
python audit_coverage.py --repo /path/to/minimal-kan --runs rerun --out rerun/coverage_audit.json
python summarize.py --runs rerun --out rerun/summary.json
python export_reference.py --runs rerun --out rerun/reference
```

`PROTOCOL.md` specifies the algorithm, objective, primary comparison, fit caps and all evaluation rules. `run.py` saves train/validation selections, including the screened starts, before generating test points. The tests and grid evaluation do not change any selection. `audit_base.py` reconstructs all selection steps and all screen scores by independent SVD, rechecks all stored training and validation predictions, gauge and range bounds, and evaluates all original selected states with the library KAN implementation. `audit_coverage.py` independently reconstructs each regularized fit and uncertainty score with SVD, and evaluates all final states on both test points and a 201x201 grid. The additional regularization and coverage code is unchanged from the previous pilot. The compact reference export is performed only after both independent audits complete. It does not perform selection. Full raw logs and candidate coefficient records are not duplicated in Git; keep them in the research archive for archival publication.

## Verification

3860 nonlinear candidate states, 5000 independent screen scores, 3520 penalty candidates, 220 base selected states and 1100 final evaluation records (11 modes, 5 refit paths, 20 splits). Maximum independent screen RMSE discrepancy 1.05e-15; candidate train/validation RMSE discrepancies <=2.23e-16; 3140 finite-difference directional Jacobian checks, maximum relative error 1.03e-7; max SVD prediction discrepancy across all refits 1.18e-13; max native KAN discrepancy <=3.11e-15 for base/coverage states as reported by the coverage audit. All hidden coordinates within the specified range, no clipping. Raw coefficient space and selected configuration equality are not claimed across different library versions or machines.

Full rerun of the pair-change case 441010 reproduced all 9 JSON files exactly except elapsed runtime. See `replay_verification.json`. Original raw files are hashed in `reference/raw_run_sha256.txt`; results can be compared numerically after rerunning the protocol.

For future experiments use new target families and independent splits. Do not tune using the reported test results. The four equal-cap models are all retained, including the two search strategies; neither strategy is retrospectively designated the winner.
