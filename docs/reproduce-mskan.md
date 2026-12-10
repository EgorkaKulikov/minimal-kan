# Reproducing the experiments in Mini-KAN v23

To check a number or a figure in the paper, start with [Check a result](#check-a-result).
It uses the archived records or saved models without fitting models or downloading
datasets. For new fits or a replay from the original observations, go to
[Rerun an experiment](#rerun-an-experiment). No GPU is required.

## Check a result

Clone this repository and run the commands below from its root. The table
exporter needs Python 3.12 or newer but does not require installing Mini-KAN.

```sh
git clone https://github.com/EgorkaKulikov/minimal-kan.git
cd minimal-kan
python3.12 tools/reproduce_mini_kan_v23.py table-4 --out ../mini-kan-results
```

Open `../mini-kan-results/table-4.csv`. For equal variance and k = 0.5, the first
median row should be `0.963, 0.963, 0.603, 0.688, 0.676, 0.675`, in the same model
order and units as in Table 4. The next row gives the two quartiles for each model.

To check a different result, replace `table-4` with its argument below. Use
`tables` to export Tables 2–7 together. Table 1 lists the generating spaces used
in the experiments; it is not a measured result.

| In the manuscript | What to compare | Command argument |
| --- | --- | --- |
| §5.2, Table 2 | Counts of wins, losses and ties and the median coefficient-count ratio at each tolerance | `table-2` |
| §5.2, Figure 4 | Coefficient-count ratios for the twelve target functions at the two tolerances | `figure-4` |
| §5.3.1, Table 3 | Selected common and independent spaces and relative test errors | `table-3` |
| §5.3.2, Table 4 | Confirmatory oscillation–heat experiment: median and quartiles of test RMSE, in units of 10⁻³ | `table-4` |
| §5.4.1, Table 5 | Structured two-layer networks: median and quartiles of test RMSE | `table-5` |
| §5.4.2, Table 6 | Nonlinear two-layer networks: median, quartiles and maximum test RMSE, in units of 10⁻³ | `table-6` |
| §5.4.2, Figure 5 | Eight pointwise error maps calculated from the models used in Table 6 ([extra setup](#figure-5-reconstruct-the-error-maps)) | `figure-5` |
| §5.5, Table 7 | Five-fold median test RMSE in MPa for Concrete, at 32 and 40 coefficients | `table-7` |
| §5.5, Figure 6 | Generating space of each input edge in the five Concrete folds at 40 coefficients | `figure-6` |

The exporter writes files named after the requested result. Tables report the
paper's units and printed precision. For example, Table 2 gives `8/0/4` and
`10/0/2` wins/losses/ties and median ratios of `1.18` and `1.50`. In Table 7 the
independent-space model has median RMSE `7.1938` MPa at 40 coefficients. Figures
4 and 6 export the values plotted in the paper rather than its typeset PDFs.
In `figure-4.csv`, `hk`, `hp`, `dk`, and `dp` are panels (a)–(d): sine or damped
sine, combined with a kink or a peak. Within each panel, `low`, `mid`, and `high`
are the three frequencies from left to right. In `figure-6.csv`, the features
are ordered as in the figure and `E-` and `E+` denote E− and E+.

### Figure 5: reconstruct the error maps

This step evaluates the saved models on the same 201 × 201 grid as the paper.
It takes the median at each grid point across ten models per panel, not the
median of ten RMSEs. It needs the local Mini-KAN and bench packages for the
spline evaluator and plotting, but it does not refit the models.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e . -e ./bench
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python tools/reproduce_mini_kan_v23.py figure-5 --out ../mini-kan-results
```

Compare the matched and detuned rows and the four model columns with Figure 5.
Open `../mini-kan-results/figure-5.png`. The underlying arrays are in
`figure-5.npz`; `figure-5-grid-check.csv` checks each of the 80 model evaluations
against the archive. The map uses a common logarithmic color scale. The layout
and fonts need not match the manuscript PDF.

## Rerun an experiment

Use this part if you want to repeat fitting or verify an earlier stage of the
calculation, not just reconstruct the reported result. The original split
schedules and validation rules are kept by the experiment scripts. Keep the
new output separate from the archived reference files. Across platforms, expect
numerical agreement, not identical floating-point bytes.

### Synthetic experiments: setup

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

### Coefficient counts and additive models (Tables 2–3)

For Table 2, recalculate the reported counts and ratios from the archived
error curves (no fitting):

```sh
python -B experiments/param-efficiency/paper-unified-analysis/run.py --output "$OUT/coefficients"
```

The first command writes `coefficients/analysis.json`. Its `summary` has two
quadratic comparison rows (`method=B`) and `pairs` has the per-target ratios.

To repeat a sample of the fits against the archive, run this separately:

```sh
python -m minimal_kan_bench.cli resample param-efficiency --cells 8 --steps 3 --seeds 1
```

This does not rerun the full sweep. The [experiment protocol](../experiments/param-efficiency/PROTOCOL.md)
describes the complete sweep and its inputs.

For Table 3, replay the saved coefficient vectors and independently refit the
81 candidates on the original samples:

```sh
python experiments/adaptive-multilayer/pilot/verify_portable.py --repo "$REPO" --out "$OUT/additive"
```

Read `n20` in `additive/portable_verification.json`. The selected pairs should
be `(H2,H2)` and `(T2,H2)`, with relative test errors of about `2.56e-5` and
`2.20e-15`. This verifier also runs an older check not used in v23; only the
`n20` entry is needed here.

### Oscillation–heat experiment (Table 4)

```sh
python experiments/section7-controls/run.py --repo "$REPO" --out "$OUT/thermal-confirmatory"
```

This refits the six models on the ten confirmatory splits. In
`thermal-confirmatory/results.json`, read `groups[].models` for each input scale
and coupling. Multiply `median`, `q1` and `q3` by 1,000 to compare with
`table-4.csv` in the paper’s units. Add `--first-series` and use a different output path to repeat
also the independent initial series mentioned in the text. See the
[thermal protocol](../experiments/section7-controls/README.md).

### Two-layer networks (Tables 5–6)

For Table 5, rerun the ten splits for each target:

```sh
python experiments/adaptive-multilayer/pilot/rotation_pilot.py --repo "$REPO" --out "$OUT/rotation"
```

In `rotation/results.json`, group `rows` by `target` and `mode`. Calculate
the median and the linearly interpolated 25th and 75th percentiles of
`test_rmse` in each ten-split group and compare them with `table-5.csv`.

Table 6 is the longest synthetic rerun: the full protocol uses 20 splits
and 3,860 nonlinear fits. Use the saved-result route above to check just the
reported numbers. To repeat the fits and numerical audits:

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

### Concrete: replay the five saved selections (Table 7 and Figure 6)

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
archived-result export from **Check a result**. Compare errors numerically at
the printed precision and the space labels exactly. See the [experiment
protocol](../experiments/real-data-regression/compact/PROTOCOL_RESERVE.md)
for the split, regularization and independent numerical checks.

### Concrete: repeat model selection

Use the variables and downloaded CSV from the replay above. This step is more
expensive: it repeats the inner-fold search. It writes all five selections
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
