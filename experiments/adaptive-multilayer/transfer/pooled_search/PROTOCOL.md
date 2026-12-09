# Pooled-start search: prospective protocol v1

Motivation (from the transfer experiment v1.1, including its early diagnostics):
The independent path allocates its first 25 fits to one rotation start per pair;
the common-output control allocates 20 of its 25 fits to restarts. Bad validation
error may already be present before the hidden sweep. Test whether moving some
of the final nonlinear search budget to this initial pool reduces that failure.
This is an optimizer/search allocation hypothesis, not a new spline architecture.

## Fixed method
Use the same library, targets, loss, 72 coefficients, dictionary, training and
validation sample sizes, gauge/range, analytic Jacobian, max_nfev=70, and final
coverage-selected jump refit as transfer v1.1. The four original 66-fit controls
run unchanged on the same fresh splits. Add one new path, pooled_all:
1. Fit all 25 ordered output pairs from their original pair-specific rotation
   starts, and all 20 additional diagonal-pair fixed-angle restarts (45 unique
   fits; diagonal rotation fits are counted once). Choose the minimum validation
   RMSE over the 45 states, retaining the original deterministic order in ties.
2. From that state, perform the identical four-edge substitution sweep (16 fits;
   incumbent retained), retaining five snapshots. Both heterogeneous and
   homogeneous spaces remain eligible.
3. Screen all 25 pairs from all five snapshots by the same train-only ridge
   output fits and validation RMSE as alternating_all (125 screens). For each
   pair retain its best snapshot. Sort the 25 pair scores by validation RMSE,
   ties in lexicographic pair order. Optimize only the first five pairs from
   their retained snapshots (5 nonlinear fits). Keep the minimum validation
   RMSE over those fits and the stage-2 incumbent.
Total 45+16+5=66 nonlinear fits and 125 stage-3 linear screens per pooled path.
No hidden-space or penalty changes, no test-driven selection. Rotation search
and actual function/Jacobian evaluations may differ; equality is a fit cap,
not equal time or FLOPs. Relative to the common-output control this path has
more rotation initializations and screens. Record these explicitly. No claim
that this isolates a pure architectural effect.

## Split plan
Same four fixed targets (ridge_mix, rational_product, localized, cross_chirp),
no changes to target parameters. Pilot: one fresh split per target, seeds
530001,531001,532001,533001. Confirmation: ten fresh splits per target,
540001..540010,541001..541010,542001..542010,543001..543010. As before, offsets
+100 validation, +200 test; no overlapping seed identifiers with PR #9 or
transfer v1.1. No pooling pilot with confirmation or earlier transfer splits.
No filtering based on outcomes. Any scientific change requires a new protocol
and new seeds. A technical failure is logged; retry only identical method.

## Evaluation
Complete both independent audits on each planned series: candidate selection,
all fixed-hidden scores (independent SVD), gauge/range, finite-difference
Jacobian, final SVD and native KAN forward, all regularizer candidates and
201x201 grid. Record full states and costs, test RMSE, maximum test and grid
errors and grid RMSE, median/Q1/Q3/max, wins/ties/losses (absolute 1e-13),
paired relative reduction. Primary contrasts are pooled_all vs alternating_all
and vs alternating_common_output on random-test RMSE, separately by family
(8 one-sided exact sign tests, Holm correction). Other controls and grid
metrics are secondary. Report every outcome. A pilot is only feasibility and
exploration; a successful pilot does not establish general improvement.

This protocol was fixed before new pilot outcomes. Original transfer v1.1
results are reported separately; they motivate but do not confirm the new method.
