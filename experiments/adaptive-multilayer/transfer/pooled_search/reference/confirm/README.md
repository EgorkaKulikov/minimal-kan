# Complete pooled-start confirmation

Prespecified protocol and implementation hashes: 65d751ae10edb12e3e6eabd74c9e8c7a79d87803. All 40 fresh splits (10 per target), all 5 primary 66-fit models. The four pilot splits are excluded. No algorithm or target changes after the pilot.

Median / maximum random-test RMSE across splits (1e-3):

| Target | Common output | Polynomial hidden | Original all adaptive | Frozen pair | Pooled |
|---|---:|---:|---:|---:|---:|
| ridge_mix | 0.467/0.548 | 0.463/0.499 | 0.463/0.540 | 0.466/0.596 | 0.463/0.548 |
| rational_product | 0.077/0.080 | 0.083/0.091 | 0.084/25.350 | 0.081/1.210 | 0.077/0.084 |
| localized | 24.319/35.475 | 26.768/65.544 | 62.770/68.236 | 29.038/43.270 | 21.716/30.045 |
| cross_chirp | 14.872/17.763 | 14.766/15.992 | 15.121/17.620 | 15.038/16.644 | 14.822/17.620 |

Pooled vs original adaptive wins/ties/losses: 0/9/1, 7/3/0, 8/1/1, 4/5/1; median paired reductions 0%, 6.96%, 55.40%, 0%. Pooled vs common: 1/6/3, 0/8/2, 6/2/2, 5/2/3; paired median reductions 0%, 0%, 0.33%, 0.14%. None of eight primary Holm-adjusted one-sided sign tests reaches 0.05; adjusted p against original on rational and localized are 0.0625 and 0.13671875. Large effects are descriptive evidence of search robustness, not universal advantage.

The rational failures on 541004 and 541005 are rescued to exactly the common control's errors (~7.8e-5); max grid absolute error decreases from 0.176665 to 0.000692. Localized: 8/10 pooled initial states are diagonal restarts, 7/10 final output pairs are mixed; median grid RMSE decreases from 0.064381 to 0.021752. Actual nfev pooled vs original: 42476 vs 42324 (rational), 36454 vs 35960 (localized), 149714 vs 141975 overall. Equal fit caps and stage-3 screens, not equal runtime. No test on PR #9 manufactured matched/detuned target.

Audits passed: 8560 candidates, 15000 screens, 8320 penalty candidates, 2600 evaluations, 520 base/1040 coverage states; no clipping. 2944 unique fits reached cap. Max native delta 7.11e-15; max SVD discrepancy 1.35e-12; max Jacobian error 1.56e-7. Independent NumPy replay of all 200 primary states: max metric delta 3.78e-15, max SVD prediction delta 8.31e-14.

primary_test_rmse.csv contains all 200 primary test RMSE values in wide form (40 seeds x 5 models); seed groups 540/541/542/543 correspond to the four target rows above. Full compact reference (all 2600 rows, 200 selected states, audit, manifests, costs, raw file hashes) is committed in this directory as `complete_reference.zip` (identical to the separate downloadable archive mskan_pooled_confirm_reference.zip), SHA-256 dffeedfae9ed74aa698610bcae5c5a0f0bdabe0d62fc00ea6218be4c7f8a203a. Full raw logs and compact export are regenerable using the frozen pooled-search protocol and script.

From the pooled_search directory, run `python verify_reference.py reference/confirm/complete_reference.zip` to validate the archive and its consistency with the published per-split RMSE table without retraining. This check passed on the committed archive bytes; it does not replace the numerical audits recorded above.
