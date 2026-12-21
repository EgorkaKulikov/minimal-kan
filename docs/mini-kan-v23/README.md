# Reproducing the Mini-KAN paper

This is the reproduction guide for the six experiments in §5. It separates checking preserved results, rebuilding figures, evaluating frozen selections, and fitting models again. The paper release pins the materials; it is not a new library version or a claim that every experiment was rerun on the release commit.

## Check saved results

Check out the paper release and run commands from the repository root unless noted otherwise. This route requires Git and Python 3.12, not a model fit, GPU or dataset download.

```sh
git clone https://github.com/EgorkaKulikov/minimal-kan.git
cd minimal-kan
git checkout --detach paper-ml-v1
OUT=$(mktemp -d)
for table in table-2 table-3 table-4 table-5 table-7; do
  python3.12 -B docs/mini-kan-v23/reproduce.py "$table" --out "$OUT"
done
SLSQP=experiments/adaptive-multilayer/nonlinear-slsqp/reference
(cd "$SLSQP" && shasum -a 256 -c outputs.sha256) &&
cp "$SLSQP/table-6.csv" "$OUT/table-6.csv"
printf 'Table files: %s\n' "$OUT"
```

| Where | Saved results and inputs | What to check |
| --- | --- | --- |
| §5.2, Table 2 / Figure 4 | [Accepted summary](../../experiments/param-efficiency/paper-unified-analysis/reference/accepted-summary.json), [Figure 4 ratios](figures/coefficient-ratios.csv) | Wins/ties and median coefficient-count ratios at two tolerances; 24 plotted ratios |
| §5.3.1, Table 3 | [Validation scan](../../experiments/heterogeneous-edges/paper-n20-validation/reference/scan.json) | Selected spaces and relative test L2 errors, not RMSE |
| §5.3.2, Table 4 / Figure 5 | [Initial series](../../experiments/section7-controls/initial_results.csv), [confirmatory series](../../experiments/section7-controls/confirmatory_results.csv), [frequency search](../../experiments/section7-controls/run.py#L159-L224) | Table 4 uses the second series only; Figure 5 and the 120 paired comparisons use both |
| §5.4.1, Table 5 | [Rotation results](../../experiments/adaptive-multilayer/pilot/rotation_10/results.json) | Test RMSE medians and quartiles by target and selection rule |
| §5.4.2, Table 6 / Figure 6 | [SLSQP table](../../experiments/adaptive-multilayer/nonlinear-slsqp/reference/table-6.csv), [map arrays](../../experiments/adaptive-multilayer/nonlinear-slsqp/reference/figure-5.npz), [comparison data](../../experiments/adaptive-multilayer/nonlinear-slsqp/reference/numeric-prose.json) | Coverage-selected jump penalty; Table 6 RMSE in units of 10⁻³. The historical filename `figure-5.npz` now supplies Figure 6 |
| §5.5, Table 7 / Figure 7 | [Concrete reserve results](../../experiments/real-data-regression/compact/reference/concrete_reserve_results.json) | Five-fold median RMSE in MPa for 32 and 40 coefficients; space labels for both arms at 40 coefficients |

Table 1 specifies the dictionary, not measured outputs. As a quick check of Table 4, the first median row (equal variance, k = 0.5) is `0.963, 0.963, 0.603, 0.688, 0.676, 0.675` in the paper's units. The historical exporter’s `tables`, `table-6` and `figure-5` targets include or refer to the earlier nonlinear solver: **do not use them for the current SLSQP results**. Its `figure-6` CSV target is retained for compatibility and contains the independent-selection data for current Figure 7.

## Build figures without fitting

The figure scripts use NumPy and Matplotlib (reference versions 2.5.2 and 3.11.1, with DejaVu Sans). They write PDF and SVG with English labels. No library installation or raw Concrete CSV is needed. They retain the numerical inputs and panel order, but the labels and output bytes differ from the paper PDFs.

```sh
python3.12 -m venv .venv-figures
PLOT=.venv-figures/bin/python
"$PLOT" -m pip install 'numpy==2.5.2' 'matplotlib==3.11.1'
FIG=docs/mini-kan-v23/figures
PLOTS=$(mktemp -d)
"$PLOT" -B "$FIG/make_theory.py" --output-dir "$PLOTS"
"$PLOT" -B "$FIG/make_training_thermal.py" --output-dir "$PLOTS"
"$PLOT" -B "$FIG/render_experiment_figures.py" --output "$PLOTS"
```

| Figure | Output stem | Input |
| --- | --- | --- |
| 1 and 2 | `basis`, `architecture` | Basis curves and layer schematic |
| 3 | `training_scheme` | Diagram of space selection and variable projection |
| 4 | `coefficients` | Frozen fresh-analysis ratios, with the same Table 2 rounded aggregates; the line at 1 is not a tie criterion |
| 5 | `thermal_experiment` | Analytic components and 120 selections from the two published thermal CSVs |
| 6 | `error_maps` | Eight SLSQP pointwise medians on the 201 × 201 grid; `x1` is the first saved spatial axis |
| 7 | `concrete_spaces` | Published Concrete archive; all 40 independent labels and the common space match the frozen figure inputs |

The additional `error_ratios` figure is not in the paper. It plots `log10(E_j/E_1)` for pointwise median absolute errors, not the median of error ratios across fits. The data readers check their frozen inputs; this is not re-evaluation of stored models or retraining.

## Refit or re-evaluate synthetic models

Use a new output directory. The archived compactness analysis has a strict source stamp. The separate `c6a38f9` checkout below is needed for that historical wrapper, not for the paper release or the SLSQP series.

### Compactness (§5.2)

```sh
(
  set -e
  OUT=$(mktemp -d)
  git clone https://github.com/EgorkaKulikov/minimal-kan.git "$OUT/source"
  cd "$OUT/source"
  git checkout --detach c6a38f91d4ae9b5fad591af295dabd96abc4c181
  python3.12 -m venv .venv
  . .venv/bin/activate
  python -m pip install -e . -e ./bench
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B experiments/param-efficiency/paper-unified-analysis/run.py --output "$OUT/analysis"
  python -B -m minimal_kan_bench.cli resample param-efficiency --cells 8 --steps 3 --seeds 1
)
```

The first command using the experiment code reaggregates the archived curves. The second repeats a **sample** of fits, not the 24 complete curves behind the paper. See the [sweep protocol](../../experiments/param-efficiency/PROTOCOL.md) for the complete inputs and stopping rule. The paper's 24 curves were also recomputed at the v3.0.0 library revision and checked against Table 2 and the Figure 4 input. This guide does not present the sample command as a full-sweep launcher.

### Additive and structured models (§§5.3–5.4.1)

From the paper checkout:

```sh
python3.12 -m venv .venv-synthetic
. .venv-synthetic/bin/activate
python -m pip install -e '.[bench]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=$PWD
OUT=$(mktemp -d)
python -B experiments/adaptive-multilayer/pilot/verify_portable.py --repo "$REPO" --out "$OUT/additive"
python -B experiments/section7-controls/run.py --repo "$REPO" --out "$OUT/thermal-initial" --first-series
python -B experiments/section7-controls/run.py --repo "$REPO" --out "$OUT/thermal-confirmatory"
python -B experiments/adaptive-multilayer/pilot/rotation_pilot.py --repo "$REPO" --out "$OUT/rotation"
```

- **Additive:** read `n20` in `additive/portable_verification.json`. The verifier re-evaluates saved states **and** refits the additive candidates; it also checks an older, unrelated structure-class result. The expected selections are `(H2,H2)` and `(T2,H2)`, with relative errors of about `2.56e-5` and `2.20e-15`. The refit output does not preserve every candidate's fresh coefficients and predictions.
- **Oscillation–heat:** use `groups[].models` in `thermal-confirmatory/results.json`; multiply the RMSE summaries by 1,000 for Table 4. Keep both runs separate. The paired results depend on common `(seed, scale, k)` keys, not comparisons of pooled medians. See the [thermal protocol](../../experiments/section7-controls/README.md) for the scope of the two published series.
- **Structured two-layer model:** group `rotation/results.json` `rows` by `target` and `mode`; compare median and linearly interpolated quartiles of `test_rmse` with Table 5. The first three splits had also been used for exploratory work.

The additive, two thermal, and rotation checks were performed at the v3.0.0 library revision. Compare at the reported precision (and by near-zero error scale for Table 3), not by expecting identical floats across platforms.

## SLSQP: nonlinear first layer (§5.4.2, Table 6 and Figure 6)

The reference numbers are from the SLSQP series using the frozen v3.0.0 library
inputs (`d0e0eb31a2e374ff778cbc33d48a3836a0f6b78b`). The SLSQP drivers and
reference artifacts were added in `d78378fc0504fe212e337cc39d8340ab441f2b70`.
They are not the historical `nonlinear/` solver. Read the saved arrays to build
Figure 6 without fitting or evaluating models. The original fit traces and
review approval are not distributed, so replay of those frozen SLSQP selections
is not provided. A new series uses the following fit, review and eval phases.


Reference platform: macOS 15.5 arm64, Python 3.12.4, NumPy 2.5.2, SciPy 1.18.1,
Torch 2.13.0. The commands below use POSIX process groups and require the pinned
Python and wheels; numerical identity is not promised on a different platform.
Use a fresh paper checkout (no bytecode caches under `src/`). The scripts import the
checked-out library directly; do not install another copy of it.

From the repository root, with `python3.12` resolving to Python 3.12.4:

```sh
P=experiments/adaptive-multilayer/nonlinear-slsqp
python3.12 -m venv .venv-r41
PY=.venv-r41/bin/python
"$PY" -m pip install --only-binary=:all: -r "$P/requirements.txt"
unset PYTHONPATH PYTHONOPTIMIZE
mkdir -p r41-local
RUN=r41-local/run
OUT=r41-local/aggregate
APPROVAL=r41-local/review/approval.json
"$PY" -B "$P/batch_controller.py" fit --run-dir "$RUN" --timeout-seconds 14400
"$PY" -B "$P/batch_controller.py" seal --run-dir "$RUN" --timeout-seconds 600
```

Use a new run directory and ample disk space. The timeout values are examples
in seconds, not compute budgets per fit. The controller runs two workers with
one BLAS/Torch thread each. Fit uses only the 512 training and 512 validation
samples per split and fixed unlabeled coverage probes. The frozen schedule has
20 jobs (10 per regime), with seeds 440001–440010 and 441001–441010 and split
seed offsets 0, 100 and 200. Each job runs 193 fits: 25 pair fits, 20 common
restarts, three stage-2 arms of 16 and four stage-3 arms of 25. Seal requires
all 20 successful receipts, hashes all 202 fit files and prints `seal.json`'s
SHA-256. Interrupted phases cannot be resumed in place; keep the records for
inspection and start again in a new directory.

An **independent reviewer** must now inspect the fit and seal, record the seal
SHA-256, and provide a report and a separate approval JSON outside `$RUN`.
The controller never generates these files. Approval has six fields:

| Field | Required value |
| --- | --- |
| `verdict` | `GO` |
| `reviewer` | Nonempty independent reviewer identifier |
| `review_report` | Report path relative to the approval JSON's directory, without `..` |
| `review_sha256` | SHA-256 of the report bytes |
| `protocol_sha256` | `10cbabb5de13d69a52029342f6734668af3378400c0c36f685564933dadc6efa` |
| `seal_sha256` | SHA-256 of this run's `seal.json`, as recorded by the reviewer |

After receiving that approval, in the same shell:

```sh
"$PY" -B "$P/batch_controller.py" eval --run-dir "$RUN" --timeout-seconds 3600 --approval "$APPROVAL"
SEAL_SHA=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["seal_sha256"])' "$APPROVAL")
"$PY" -B "$P/aggregate.py" --run-dir "$RUN" --out-dir "$OUT" --approval "$APPROVAL" --seal-sha "$SEAL_SHA"
(cd "$OUT" && shasum -a 256 -c outputs.sha256)
```

Evaluation verifies immutable inputs, the full seal and the approval before
sampling the 4,096 held-out points per job. Aggregation verifies the receipts,
reevaluates saved coefficients without fitting, and checks its inputs again
before writing. New outputs go only to `$RUN` and `$OUT`, never to `reference/`.
The approval is a file-based procedural gate, not a digital signature or proof
of reviewer identity. A completed rerun does not constitute scientific acceptance.

## Concrete (§5.5, Table 7 and Figure 7)

### Replay the five saved selections

Return to the paper checkout. You need Node.js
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
python3.12 docs/mini-kan-v23/reproduce.py table-7 --concrete-replay "$RUN" --out "$OUT/replayed"
python3.12 docs/mini-kan-v23/reproduce.py figure-6 --concrete-replay "$RUN" --out "$OUT/replayed"
```

This evaluates the frozen selections on the outer folds without repeating
configuration search. Compare the two new CSVs in `$OUT/replayed` with the
archived-result export from the [saved-results section](#check-saved-results).
Compare errors at the printed precision and the space labels exactly. See the [experiment
protocol](../../experiments/real-data-regression/compact/PROTOCOL_RESERVE.md)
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
  python3.12 docs/mini-kan-v23/reproduce.py table-7 --concrete-replay "$RUN" --out "$OUT/fresh"
  python3.12 docs/mini-kan-v23/reproduce.py figure-6 --concrete-replay "$RUN" --out "$OUT/fresh"
)
```

Compare both CSVs in `$OUT/fresh` with the saved-result export. If a near-tie in
validation changes a selected space, report the changed fold rather than
silently dropping it from the comparison.

The checks use the 704 reserved rows from the 1,030-row pinned CSV and the
frozen groups at `experiments/real-data-regression/reference/concrete_groups_tol1.json`.
Do not sort or substitute rows. The `figure-6` exporter name is historical;
its CSV corresponds to the independent panel of Figure 7. The full figure
also shows the common space (E− in all five reported folds). The Node drivers
are self-contained; rerunning them is not a rerun against the Python library.
Both Concrete routes were checked in the work preceding the paper release.
