# T-ML-12L locality addendum — protocol binding

The historical frozen protocols are provided as English translations in
`PROTOCOL-p1.md` and `PROTOCOL-p2.md`. Their original source hashes and
translation hashes are recorded separately in `PROVENANCE.json`. p2 amends p1; the record tag remains
`T-ML-12L-p1`. These are historical protocols, not a new preregistration.
This English operational summary does not amend either protocol.

## Stored input and analysis

Read `../results/raw/L/full.jsonl` of `param-efficiency`; keep rows tagged
`region_addendum = "T-ML-12L-p1"`. The raw is not copied into this addendum.
For each target/method/parameter node, take the median of finite `away`
metrics among successful final seeds; fewer than six usable seeds means
no data. Last-computed nodes include failed/inadmissible node records.

For each class-C target, compare at one parameter count: the minimum of
the last computed counts of our method and all global methods with an
OK row. Read every method at this same count (do not interpolate). The
rival is the global method with the smallest median away-RMSE there.
The ratio is rival error / our error. Use the two-sided sign test, the
original median order-statistics interval, and the p2 outcome rule.
Both errors below 1e-13 is a verification cell; relative ties use 1e-12.
The headline radius is 0.1. With fewer than six nonzero signs a win/loss
is not testable, but the original equivalence rule is still evaluated.

The local B2/B3 comparison is descriptive and uses its own common node.
Sensitivity radii 0.05 and 0.2, maximum errors, and kink/peak subgroups
are descriptive, not additional corrected hypothesis tests. The original
B3 comparison wording is taken from the recomputed analysis, not inferred
from the manuscript. Failed seeds are omitted here, unlike the parent
H12 parameter-efficiency protocol, where they block a node.

## Recovery boundary

The scripts reproduce the stored regional analysis and table bodies. They
perform no fitting, training, model prediction, or timing. Historical raw
commit/dirty fields are preserved but do not reconstruct an unknown dirty
diff or exact historical launch command. `PROVENANCE.json` records the
current recovery and every input/source hash instead.
