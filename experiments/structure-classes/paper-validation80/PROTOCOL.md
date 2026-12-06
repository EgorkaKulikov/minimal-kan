# Protocol

Two analytic targets, four bases, ten initialization seeds and 1200 Adam updates per cell. All models have 72 trainable coefficients. Data are drawn in train/test/validation order, but the reserved test target is first evaluated after every selected checkpoint is sealed. Select the first strict validation minimum over 49 checks. Sixty of 80 selections reach the budget edge: results are descriptive fixed-budget performance, not convergence. Old test-selected depth/residual experiments are distinct historical series.
