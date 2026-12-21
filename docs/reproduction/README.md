# Reproduce the Mini-KAN paper

## 1. Build Tables 2–7 and Figures 1–7 from saved results

Use Git, a POSIX shell, `shasum`, and Python 3.12. Run these commands in the same shell:

```sh
set -e
git clone https://github.com/EgorkaKulikov/minimal-kan.git
cd minimal-kan
git checkout --detach paper-ml-v1
python3.12 -m venv .venv-plots
PY=.venv-plots/bin/python
"$PY" -m pip install 'numpy==2.5.2' 'matplotlib==3.11.1'
OUT=$(mktemp -d)
TOOLS=tools/reproduction
SLSQP=experiments/adaptive-multilayer/nonlinear-slsqp
for n in 2 3 4 5 7; do
  "$PY" -B "$TOOLS/reproduce.py" "table-$n" --out "$OUT/tables"
done
(cd "$SLSQP/reference" && shasum -a 256 -c outputs.sha256)
cp "$SLSQP/reference/table-6.csv" "$OUT/tables/table-6.csv"
"$PY" -B "$TOOLS/figures/make_theory.py" --output-dir "$OUT/figures"
"$PY" -B "$TOOLS/figures/make_training_thermal.py" --output-dir "$OUT/figures"
"$PY" -B "$TOOLS/figures/render_experiment_figures.py" --output "$OUT/figures"
printf 'Tables: %s\nFigures: %s\n' "$OUT/tables" "$OUT/figures"
```

The tables are CSV files. Figures 1–7 are PDF and SVG files, respectively named
`basis`, `architecture`, `training_scheme`, `coefficients`, `thermal_experiment`,
`error_maps`, and `concrete_spaces`. The rendered figures have English labels.
Table 1 is the experiment dictionary in the paper, not a measured result.
This step does not fit or evaluate models or download the Concrete dataset.

## 2. Run the experiments again

Start from the paper checkout. Compare new results at the precision reported in
the paper; exact floating-point agreement across platforms is not expected.

### Compactness (Table 2 and Figure 4)

Use step 1. There is no end-to-end command in this release to recompute all 24
coefficient-count curves and aggregate the paper's results from the fresh fits.
The benchmark's sample rerun and the saved-curve analysis are not that command.

### Additive, thermal and rotation experiments (Tables 3–5)

```sh
python3.12 -m venv .venv-synthetic
PY=.venv-synthetic/bin/python
"$PY" -m pip install -e '.[bench]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RERUN=$(mktemp -d)
P=experiments/adaptive-multilayer/pilot
"$PY" -B "$P/verify_portable.py" --repo "$PWD" --out "$RERUN/additive"
"$PY" -B experiments/section7-controls/run.py --repo "$PWD" --out "$RERUN/thermal-initial" --first-series
"$PY" -B experiments/section7-controls/run.py --repo "$PWD" --out "$RERUN/thermal-confirmatory"
"$PY" -B "$P/rotation_pilot.py" --repo "$PWD" --out "$RERUN/rotation"
printf 'New synthetic results: %s\n' "$RERUN"
```

The commands print their results and save them in the named subdirectories.
For Table 3 use the additive refit (relative test L2 error). For Table 4 use
only the confirmatory run and multiply RMSE by 1,000. The paired comparisons
in the text use both runs. For Table 5 use the rotation run's RMSE summaries.
The figures in step 1 use the published inputs, not these rerun outputs.

### Nonlinear first layer with SLSQP (Table 6 and Figure 6)

Use Python **3.12.4**. The pinned wheels were used on macOS 15.5 arm64.
The script imports the checkout directly; use a separate clean checkout.

```sh
RERUN=$(mktemp -d)
git clone --branch paper-ml-v1 --single-branch https://github.com/EgorkaKulikov/minimal-kan.git "$RERUN/source"
cd "$RERUN/source"
SLSQP=experiments/adaptive-multilayer/nonlinear-slsqp
python3.12 -m venv .venv-slsqp
PY=.venv-slsqp/bin/python
"$PY" -m pip install --only-binary=:all: -r "$SLSQP/requirements.txt"
unset PYTHONPATH PYTHONOPTIMIZE
RUN="$RERUN/fit"
REVIEW="$RERUN/review"
mkdir "$REVIEW"
"$PY" -B "$SLSQP/batch_controller.py" fit --run-dir "$RUN" --timeout-seconds 14400
"$PY" -B "$SLSQP/batch_controller.py" seal --run-dir "$RUN" --timeout-seconds 600
```

Before testing, an independent reviewer must check the fit and seal, record the
verified seal digest, and place their report at `review.md` in `$REVIEW`.
Only if they approve, the reviewer sets `REVIEWER` to their identifier and
`SEAL_SHA` to the recorded digest, then creates the approval file:

```sh
REVIEWER='REPLACE_WITH_REVIEWER_IDENTIFIER'
SEAL_SHA='REPLACE_WITH_REVIEWED_SEAL_SHA256'
"$PY" - "$REVIEW" "$REVIEWER" "$SEAL_SHA" <<'PY'
import hashlib, json, sys
from pathlib import Path
review = Path(sys.argv[1])
report = review / 'review.md'
with (review / 'approval.json').open('x', encoding='utf-8') as stream:
    json.dump(dict(verdict='GO', reviewer=sys.argv[2], review_report=report.name,
                   review_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                   protocol_sha256='10cbabb5de13d69a52029342f6734668af3378400c0c36f685564933dadc6efa',
                   seal_sha256=sys.argv[3]), stream)
PY
```

After receiving the approval and its seal digest, evaluate and aggregate:

```sh
"$PY" -B "$SLSQP/batch_controller.py" eval --run-dir "$RUN" --timeout-seconds 3600 --approval "$REVIEW/approval.json"
"$PY" -B "$SLSQP/aggregate.py" --run-dir "$RUN" --out-dir "$RERUN/results" \
  --approval "$REVIEW/approval.json" --seal-sha "$SEAL_SHA"
printf 'New Table 6 and Figure 6 data: %s\n' "$RERUN/results"
```

The new `table-6.csv` contains the test results and `figure-5.npz` holds the
fresh error-map arrays for Figure 6. The original fit traces are not distributed.

### Concrete strength (Table 7)

Use Node.js and `curl`. The pinned CSV is from a public mirror of the [UCI
Concrete Compressive Strength dataset](https://doi.org/10.24432/C5PK67). Keep
its row order. Fit all five folds before running the outer-fold evaluation.

```sh
set -e
RERUN=$(mktemp -d)
D=experiments/real-data-regression
P="$D/compact"
REF="$D/reference/concrete_groups_tol1.json"
CSV="$RERUN/concrete.csv"
curl -fL 'https://raw.githubusercontent.com/HansenHan/ML_UCI_Concrete_Compressive_Strength/105792bdae94c122f7e5bab77d1085f00c840e7b/Concrete_Data.csv' -o "$CSV"
test "$(git hash-object --no-filters "$CSV")" = 97cc8ffa7e0f128e0cc46ad25be1329d3beb2912
mkdir "$RERUN/fit" "$RERUN/eval"
for f in 0 1 2 3 4; do
  script=reserve_fast.mjs
  if [ "$f" = 0 ]; then script=reserve.mjs; fi
  node "$P/$script" fit concrete "$CSV" "$REF" "$f" - "$RERUN/fit/concrete_$f.json"
done
for f in 0 1 2 3 4; do
  node "$P/reserve_fast.mjs" evaluate concrete "$CSV" "$REF" "$f" \
    "$RERUN/fit/concrete_$f.json" "$RERUN/eval/concrete_$f.json"
done
python3.12 -B tools/reproduction/reproduce.py table-7 --concrete-replay "$RERUN/eval" --out "$RERUN/tables"
printf 'New Table 7: %s\n' "$RERUN/tables/table-7.csv"
```
