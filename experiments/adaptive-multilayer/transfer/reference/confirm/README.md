# Completed transfer confirmation (protocol v1.1)

Protocol: 1fef46266b8f1bfb882444beceb5308243f7705b. All 40 fresh splits, four targets, four primary 66-fit paths, all intermediate modes and all five refit paths retained; pilot excluded. Frozen library tree and five original script blobs verified. No tuning after pilot. This is an informative negative/mixed transfer result, not a claim of superiority on arbitrary targets. Values below are in units 1e-3.

| Target | Common output | Polynomial hidden | All adaptive, revisit | All adaptive, frozen pair |
|---|---:|---:|---:|---:|
| ridge_mix | 0.499 | 0.451 | 0.470 | 0.482 |
| rational_product | 0.075 | 0.084 | 0.081 | 0.171 |
| localized | 19.916 | 30.272 | 51.989 | 36.509 |
| cross_chirp | 14.387 | 14.258 | 14.251 | 14.298 |

All-adaptive repeated search vs common output (wins/ties/losses): 5/3/2, 0/2/8, 0/0/10, 4/1/5. Versus polynomial hidden: 3/0/7, 5/1/4, 2/0/8, 3/0/7. None of eight primary Holm-adjusted sign tests supports superiority at 0.05 (all adjusted p=1). The rational task has three very large errors for the repeat-search path; maximum 26.799 vs common 0.080, in units 1e-3. The localized task shows early search failure: the independent stage-1 validation RMSE is worse in 10/10 splits, and after stage 3 remains worse in 10/10. This does not demonstrate an intrinsic disadvantage of the larger model class. No clipping; the median outside-observed-range SSE share of the repeated-search path on localized is 0.00361. Do not attribute the systematic difference to clipping or exclusively to coverage. On ridge_mix all repeated-search selected pairs are T2/T2; on rational_product all common pairs are T4/T4. Equal nonlinear-fit caps do not imply equal wall-clock cost. Diagnostics are retrospective, not new confirmations of mechanism.

Audit: 7720 nonlinear candidates, 10000 screen scores, 7040 penalty candidates, 2200 evaluation records, 440 base states, 880 coverage states. Max native prediction discrepancy 7.11e-15; max independent LS discrepancy 1.12e-12; max directional Jacobian error 1.88e-7. Independent NumPy-basis replay of all 160 primary states: max metric delta 3.55e-15, max SVD prediction delta 7.45e-14. See the unrounded reference files. Full logs are reconstructible using transfer.py and export_transfer.py; raw files are hashed. No claim of global convergence or universal generalization.
