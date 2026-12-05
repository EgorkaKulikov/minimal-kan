# Stable-implementation range regression

The historical stored E15 raw/analysis files are intentionally unchanged.
They describe the former implementation and remain covered by `mkbench verify`.
The migration record describes the working-range correction in the stable
implementation. `ranges.json` records a fresh check of the same existing grid,
not model training or a new experimental design.

From the repository root, after installing the library and bench:

```sh
.venv/bin/python experiments/basis-stability/recheck_ranges.py --out /path/to/new/ranges.json
```

The output must not already exist. The script calls the tracked bench
`working_range` and `borders` procedures without changing their thresholds,
mesh sizes or scan grid. It uses local frames and one torch thread. JSON
records the actual commit, source hashes and environment. Runtime and
source hashes are provenance, not quantities to compare across machines.

For both T and H, the saved scan reaches 12 with no first failing grid point,
at the two original C1 tolerances. The grid consists of multiples of 0.1;
it is not a continuous-parameter theorem and does not include exact degenerate
multiples of pi. Nonnegativity is a separate diagnostic: the T scan loses it
at 4.2, whereas the H scan reaches 12. Do not equate loss of nonnegativity
with failure of the construction or of the partition/reproduction/C1 checks.

The stored historical experiment and this regression answer different
questions. Neither output overwrites the other. The paper's conditioning
figures continue to use the historical `scale` block, whose conditioning
outcome was unchanged by migration.
