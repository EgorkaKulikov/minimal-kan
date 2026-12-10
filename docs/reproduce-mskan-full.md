# Rerun the Mini-KAN v23 experiments

To compare with the paper without fitting, start with the
[quick guide](reproduce-mskan.md). Use this page to repeat a fit or check an
earlier stage of the calculation. The experiment scripts keep the original
splits and validation rules. Keep new outputs separate from the archive.
Expect numerical agreement across platforms, not identical floating-point
bytes.

- [Synthetic experiments (Tables 2–6)](#synthetic-experiments)
- [Concrete replay and refit (Table 7 and Figure 6)](#concrete-table-7-and-figure-6)

## Synthetic experiments

### Setup

Keep the clone used for the exporter. Use a second clone for the pinned
synthetic experiment code (`c6a38f9`); the `v2.1.0` library tag alone does not
contain the complete experiment snapshot. From the parent of the first clone:

```sh
git clone https://github.com/EgorkaKulikov/minimal-kan.git mini-kan-synthetic
cd mini-kan-synthetic
git checkout --detach c6a38f91d4ae9b5fad591af295dabd96abc4c181
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e . -e ./bench
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO="$PWD"
OUT="$(mktemp -d)"
printf 'New experiment outputs: %s\n' "$OUT"
```

The synthetic reproduction commands were also checked on Linux CPU with
Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5 and SciPy 1.17.0. To use that older environment instead of the current package
dependencies, use the source in place (`PYTHONPATH="$REPO/src:$REPO/bench/src"`)
and install those versions plus mpmath, PyYAML and Matplotlib. That route does
not use the editable package installation above.

### Table 2: coefficient counts

For Table 2, recalculate the reported counts and ratios from the archived
error curves (no fitting):

```sh
python -B experiments/param-efficiency/paper-unified-analysis/run.py --output "$OUT/coefficients"
```

The command writes `$OUT/coefficients/analysis.json`. Its `summary` has two
quadratic comparison rows (`method=B`) and `pairs` has the per-target ratios.

To repeat a sample of the fits against the archive, run this separately:

```sh
python -m minimal_kan_bench.cli resample param-efficiency --cells 8 --steps 3 --seeds 1
```

The command reports agreement and any differences against the archive. It
does not rerun the full sweep. The [experiment protocol](../experiments/param-efficiency/PROTOCOL.md)
describes the complete sweep and its inputs.

### Table 3: additive models

Replay the saved coefficient vectors and independently refit the 81 candidates
on the original samples:

```sh
python experiments/adaptive-multilayer/pilot/verify_portable.py --repo "$REPO" --out "$OUT/additive"
```

Read `n20` in `$OUT/additive/portable_verification.json`. The selected pairs should
be `(H2,H2)` and `(T2,H2)`, with relative test errors of about `2.56e-5` and
`2.20e-15`. This verifier also runs an older check not used in v23; only the
`n20` entry is needed here.

### Table 4: oscillation–heat experiment

Use the original confirmatory splits to refit the six models:

```sh
python experiments/section7-controls/run.py --repo "$REPO" --out "$OUT/thermal-confirmatory"
```

In `$OUT/thermal-confirmatory/results.json`, read `groups[].models` for each
input scale and coupling. Multiply `median`, `q1` and `q3` by 1,000 to compare
with `table-4.csv` in the paper’s units. To repeat the independent initial
series mentioned in the paper, add `--first-series` and use a different output
path. See the
[thermal protocol](../experiments/section7-controls/README.md).

### Table 5: structured two-layer networks

For Table 5, rerun the ten splits for each target:

```sh
python experiments/adaptive-multilayer/pilot/rotation_pilot.py --repo "$REPO" --out "$OUT/rotation"
```

In `$OUT/rotation/results.json`, group `rows` by `target` and `mode`. Calculate
the median and the linearly interpolated 25th and 75th percentiles of
`test_rmse` in each ten-split group and compare them with `table-5.csv`.

### Table 6: nonlinear two-layer networks

The full protocol uses 20 splits and 3,860 nonlinear fits. Use the
[quick guide](reproduce-mskan.md#check-a-result) to check just the reported
numbers. To refit on the original splits listed in `jobs.txt` and audit the
new results:

```sh
(
  set -e
  cd "$REPO/experiments/adaptive-multilayer/nonlinear"
  if command -v sha256sum >/dev/null; then
    sha256sum -c protocol.sha256
  else
    shasum -a 256 -c protocol.sha256
  fi
  RUN="$OUT/nonlinear"
  mkdir "$RUN"
  cp jobs.txt "$RUN/"
  while read -r regime seed; do
    python run.py --repo "$REPO" --regime "$regime" --seed "$seed" --out "$RUN/run_$seed"
  done < jobs.txt
  python audit_base.py --repo "$REPO" --runs "$RUN" --out "$RUN/base_audit.json"
  python audit_coverage.py --repo "$REPO" --runs "$RUN" --out "$RUN/coverage_audit.json"
  python summarize.py --runs "$RUN" --out "$RUN/summary.json"
  python export_reference.py --runs "$RUN" --out "$RUN/reference"
)
```

Open `$OUT/nonlinear/reference/results.csv`. Keep `rule=coverage`, `kind=jump`
and these four modes, in Table 6 order: `alternating_common_output`,
`alternating_fixed_hidden`, `alternating_all`, `frozen_output_budget`.
Group the 80 rows by `regime` and `mode` (ten splits per group). In each group,
compute the median, linearly interpolated 25th and 75th percentiles, and maximum
of `test`. Multiply by 1,000 and compare with `table-6.csv`.
See the [nonlinear protocol](../experiments/adaptive-multilayer/nonlinear/README.md)
for the distinction between the reported models and the auxiliary controls.

## Concrete (Table 7 and Figure 6)

### Replay the five saved selections

Return to the first clone, where the exporter is available. You need Node.js
(no npm packages) and the [Concrete Compressive Strength dataset](https://doi.org/10.24432/C5PK67)
as the exact CSV used in the paper. The hash checks the file from the pinned
public mirror, not a local download from the UCI website. Keep the original row
order; the stored fold indices refer to it.

```sh
set -e
OUT="$(mktemp -d)"
D=experiments/real-data-regression
C="$D/compact"
REF="$D/reference/concrete_groups_tol1.json"
CSV="$OUT/concrete.csv"
RUN="$OUT/replay"
curl -fL 'https://raw.githubusercontent.com/HansenHan/ML_UCI_Concrete_Compressive_Strength/105792bdae94c122f7e5bab77d1085f00c840e7b/Concrete_Data.csv' -o "$CSV"
test "$(git hash-object --no-filters "$CSV")" = 97cc8ffa7e0f128e0cc46ad25be1329d3beb2912
mkdir "$RUN"
for f in 0 1 2 3 4; do
  node "$C/reserve_fast.mjs" evaluate concrete "$CSV" "$REF" "$f" \
    "$C/reserve_selected/concrete_$f.json" "$RUN/concrete_$f.json"
done
python3.12 tools/reproduce_mini_kan_v23.py table-7 --concrete-replay "$RUN" --out "$OUT/replayed"
python3.12 tools/reproduce_mini_kan_v23.py figure-6 --concrete-replay "$RUN" --out "$OUT/replayed"
```

This evaluates the frozen selections on the outer folds without repeating
configuration search. Compare the two new CSVs in `$OUT/replayed` with the
archived-result export from the [quick guide](reproduce-mskan.md#check-a-result).
Compare errors at the printed precision and the space labels exactly. See the [experiment
protocol](../experiments/real-data-regression/compact/PROTOCOL_RESERVE.md)
for the split, regularization and independent numerical checks.

### Refit and repeat model selection

In the same shell, use the variables and CSV prepared in the replay step.
This route takes longer because it repeats the inner-fold search. It writes all five selections
before evaluating any outer fold. The first fold uses the original solver;
the other four use the accelerated solver from the archived run.

```sh
(
  set -e
  SEL="$OUT/fresh-selected"
  RUN="$OUT/fresh-results"
  mkdir "$SEL" "$RUN"
  for f in 0 1 2 3 4; do
    script=reserve_fast.mjs
    if [ "$f" = 0 ]; then script=reserve.mjs; fi
    node "$C/$script" fit concrete "$CSV" "$REF" "$f" - "$SEL/concrete_$f.json"
  done
  for f in 0 1 2 3 4; do
    node "$C/reserve_fast.mjs" evaluate concrete "$CSV" "$REF" "$f" \
      "$SEL/concrete_$f.json" "$RUN/concrete_$f.json"
  done
  python3.12 tools/reproduce_mini_kan_v23.py table-7 --concrete-replay "$RUN" --out "$OUT/fresh"
  python3.12 tools/reproduce_mini_kan_v23.py figure-6 --concrete-replay "$RUN" --out "$OUT/fresh"
)
```

Compare both CSVs in `$OUT/fresh` with the saved-result export. If a near-tie in
validation changes a selected space, report the changed fold rather than
silently dropping it from the comparison.
