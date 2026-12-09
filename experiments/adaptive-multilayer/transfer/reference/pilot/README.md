# Pilot (4 splits, not confirmatory)

Protocol v1.1 was committed as 1fef46266b8f1bfb882444beceb5308243f7705b before training. Native frozen source and all five script blobs verified against c6a38f91. No old split was retrained. Pilot completed all four fixed jobs, including both native audits. No changes to algorithm, targets, seed schedule, or hyperparameters were made based on these outcomes.

Random-test RMSE in units 1e-3:

| Target | Common output | Polynomial hidden | All adaptive, revisit | All adaptive, frozen pair |
|---|---:|---:|---:|---:|
| ridge_mix | 0.468863 | 0.462929 | 0.465732 | 0.594365 |
| rational_product | 0.076927 | 0.081134 | 0.076927 | 0.076927 |
| localized | 19.089200 | 29.710707 | 29.908690 | 29.884464 |
| cross_chirp | 16.993150 | 15.099035 | 15.859960 | 14.634035 |

The new pilot is mixed: no method wins on all four, and the independent model can be worse despite a larger function class. The localized pilot loss is not attributable to clipping; only 0.3184% of squared error of alternating_all occurred outside the training-observed hidden ranges. Its validation error was also worse than the common-output control; this is compatible with optimization/search differences, not proof of an intrinsic architecture deficit. On rational_product the common and fully adaptive variants selected identical states and weights. These are exploratory diagnostics, not confirmatory findings.

772 nonlinear states, 1000 independent screen scores, 704 penalty candidates, 220 evaluation records, no clipping; max native prediction discrepancy 6.77e-15, max SVD prediction discrepancy 7.89e-14, max Jacobian relative discrepancy 8.42e-8. Independent NumPy basis and SVD replay of all 16 primary states: max metric delta 1.78e-15, max prediction delta 7.26e-14. All reference files are byte-verified exports from the completed local run. Use export_transfer.py after the original two audits. Full raw logs and hashes are retained in the research archive, not duplicated here. Pilot excluded from confirmation.
