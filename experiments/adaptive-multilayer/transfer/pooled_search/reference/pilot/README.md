# Pooled-start pilot (not confirmatory)

Protocol and exact implementation SHA-256 committed before new training in 65d751ae10edb12e3e6eabd74c9e8c7a79d87803. Four fresh pilot splits, all original four controls and the 66-fit pooled path. No changes to targets, dictionary, optimizer, or the prespecified confirmation. The pooled path uses 45+16+5 nonlinear fits and 125 linear screens. Results are in units 1e-3, random-test RMSE:

| Target | Common output | Polynomial hidden | Original all adaptive | Frozen pair | Pooled |
|---|---:|---:|---:|---:|---:|
| ridge_mix | 0.478938 | 0.468284 | 0.477719 | 0.465712 | 0.478938 |
| rational_product | 0.078209 | 0.087363 | 0.080184 | 0.080295 | 0.080184 |
| localized | 18.888548 | 28.563861 | 84.544275 | 63.749427 | 18.888548 |
| cross_chirp | 16.257706 | 17.089341 | 17.090386 | 16.994152 | 16.429318 |

Pooled start rescues the localized case (77.66% lower error than the original adaptive path, identical to the common-output control). It wins two, ties one and loses one vs the original adaptive path, and ties two, loses two vs the common-output path. This is evidence of a possible search robustness improvement, not established independent-space superiority. All four splits retained; pilot excluded from confirmation. Audit: 856 nonlinear candidates, 1500 screen scores, 832 penalty candidates, 260 evaluation records, 52 base states and 104 coverage states; max native delta 4.22e-15, max SVD discrepancy 5.73e-14, max Jacobian relative error 9.86e-8. Independent NumPy replay: all 20 primary states, max metric delta 6.66e-15 and max SVD prediction delta 2.65e-14. No clipping.
