# ML-R41: nonlinear multilayer search with SLSQP

This is the fresh ML-R41 series for Table 6, Figure 6 (the archived array is still named `figure-5.npz`) and the accompanying
numerical comparisons. It does not rerun or replace the historical
[`nonlinear`](../nonlinear/) experiment. It uses the archived schedule and
regularization helpers, not the archived fitted models or result files.

## Reference results

- `table-6.csv`: coverage-selected jump penalty, four stage-3 modes in each of
  two regimes; the median, linear quartiles and maximum of test RMSE are in
  units of `10^-3`.
- `figure-5.npz`: `x1`, `x2`, `regimes`, `modes`, and `median_absolute_error`
  (shape `(2, 4, 201, 201)`); pointwise median absolute error across ten seeds,
  with `x1` as the first spatial axis, no log transform. Read with
  `numpy.load(..., allow_pickle=False)`; no fit or held-out sampling is needed.
- `numeric-prose.json`: unscaled RMSE summaries, paired comparisons and counts.
- `manifest.json`: reference stack, frozen checkout inputs from `d0e0eb3`,
  protocol and historical seal hashes, and retained output hashes. The original
  fit traces (about 720 MB) and original reviewer approval are not included.

## Reproduce the paper result

Use the [SLSQP section of the paper guide](../../../docs/mini-kan-v23/README.md#slsqp-nonlinear-first-layer-542-table-6-and-figure-6) for the fit, seal, independent approval, evaluation and aggregation commands.
