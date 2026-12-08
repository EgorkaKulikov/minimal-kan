# Section 7: common-space and frequency-search controls

This is an independent replication of the manuscript's oscillatory/thermal experiment, not an exact replay of Table 4. The archive of the original thermal experiment and the original Tri-KAN implementation at b50f9df are not in the supplied main snapshot. The degree-2 Tri-KAN basis is implemented from Zhou, Eq. (2), doi:10.2139/ssrn.7246780, and independently checked against the full half-angle recurrence and the repository's normalized LocalTrig basis. No library files or existing experiments are changed.

## Protocol

All six regimes (k=0.5, 1, 2, equal variance and original scale) use 14 intervals, 16 stored coefficients per edge, and the same 512/512/4096 independent uniform train/validation/test samples per split. The thermal residual is calculated by symmetric eigendecomposition and verified against the matrix exponential. Uniform-distribution variances are computed by 128-point Gauss-Legendre quadrature. The dictionary is B, T4, T8, T12, H2, H4, H8, EP(2,6), EP(4,10). MS_common searches the nine diagonal pairs; MS_independent searches all 81. Both are selected by validation RMSE. Shared constants are removed by dropping the last column of the second edge, preserving the 32-coefficient function class (31 independent linear degrees of freedom). Fits use float64 Cholesky least squares, checked against SVD for every selected model.

Tri81 and Tri297 use the manuscript's nine sigmoid-frequency initializations, Adam learning rate 0.2, 8 or 32 updates, and the same cap (2*pi-0.001)/(3*h). The gradient of the reduced training MSE is computed using the residual and fixed LS coefficients. Tri33 and Tri65 search nested 33x33 and 65x65 grids including the frequency endpoints. Tri_refined chooses by validation from the best Adam candidate, the best 65x65 grid candidate and the endpoints of bounded L-BFGS-B refinements (up to three distinct best training grid minima and the best validation grid point; training MSE objective). This control is more expensive than the original budget, not an equal-runtime comparison or a proof of global optimality. All choices are serialized before any test predictions are computed. No refit on validation, no test-based tuning.

The initial series (seeds 2026120900 through 2026120909; includes one smoke split) was followed by a new confirmatory series (2026120910 through 2026120919), with no change in the candidate protocol. Both series were rerun after reusing the already fitted coefficients in Adam's gradient and adding selected-model SVD checks; all RMSEs and selected shapes matched their earlier runs exactly in this environment. All seeds and regimes are reported. The confirmatory series is the primary ten-split comparison; the initial series is an independent sensitivity check. Neither uses the unavailable original splits. The manuscript's medians are reproduced approximately, not asserted bitwise.

## Reproduction

From the repository root, with numpy, scipy and torch installed:

```sh
python experiments/section7-controls/run.py --repo . --out ../section7-first --first-series
python experiments/section7-controls/run.py --repo . --out ../section7-confirm
```

Use a new output directory for each run. The script writes the full selected coefficients and choices, their SHA-256 seal, candidate scan summary, checks, and test results. The committed CSVs contain every selected model's train, validation and test RMSE and selected shape; the JSON contains unrounded medians, quartiles, paired wins, paired reductions, source identity, software versions and verification results. Shape columns store zero-based dictionary indices for MS models and physical frequencies for Tri models. The separate smoke option uses 17 grid frequencies and one seed for debugging only; its Tri33/Tri65 labels do not represent the full grid sizes and should not be used as results.

## Confirmatory results

Medians in units of 1e-3, 10 splits per regime. The relative reduction is the median of per-split reductions, not the ratio of medians. Independent MS-KAN wins every paired comparison against each of MS_common and Tri_refined in both series (120/120 per control across six regimes and twenty splits). The independent selection mostly chooses T4 and EP(2,6), but not on every split. See CSV for every selected pair.

| Scale | k | B2 | MS common | MS independent | Tri297 | Tri refined | Reduction vs common | Reduction vs refined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal variance | 0.5 | 0.963 | 0.963 | 0.603 | 0.676 | 0.675 | 37.15% | 10.93% |
| Equal variance | 1 | 1.039 | 1.039 | 0.603 | 0.781 | 0.780 | 42.10% | 23.28% |
| Equal variance | 2 | 1.308 | 1.308 | 0.675 | 1.116 | 1.115 | 48.83% | 39.84% |
| Original | 0.5 | 0.935 | 0.820 | 0.603 | 0.635 | 0.634 | 26.84% | 5.29% |
| Original | 1 | 0.967 | 0.887 | 0.604 | 0.681 | 0.681 | 32.61% | 11.56% |
| Original | 2 | 1.088 | 1.079 | 0.633 | 0.849 | 0.849 | 41.82% | 26.08% |

The largest selected-model prediction discrepancy versus SVD is 9.40e-14 (960 checks across two series). The maximum basis discrepancy against the full Tri recurrence is 1.78e-15, normalized basis discrepancy against the repository is 1.73e-15, and the maximum finite-difference gradient discrepancy is 1.69e-15. The 65x65 grid tests and refinement produce errors close to Tri297, with all refinement optimizations reporting success in the confirmatory series and one non-success status in the initial series (the endpoint was retained as a candidate). This supports the interpretation that the difference on this specific target is not explained solely by too short Adam trajectories. It does not establish global optimum, general superiority, or equal computational cost. For an exact extension of Table 4, the original archive must be supplied and replayed with the same controls.
