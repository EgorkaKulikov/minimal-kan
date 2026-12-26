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

**Fitting and selection protocol.** Each nonlinear fit uses at most 1,000 SLSQP iterations and 1,000 new joint objective/gradient evaluations. Before a fit, if the range bound at a hidden node exceeds $0.99-10^{-6}$, rescale its incoming coefficients so that the bound is $0.99-10^{-6}$, leaving a margin to the constraint limit of 0.99. For trial evaluations outside $[-1,1]$, the output basis functions are extended along the endpoint tangents. This extension is used only to evaluate the objective and gradient at trial points. The fit retains the first feasible trial point with the lowest validation RMSE, including the initial point in the comparison. See the [initial-point adjustment], [trial extension], [evaluation and selection], and [solver settings].

The four variants follow three stages ([implementation]):

1. **Initial output-space pair.** All hidden edges start with polynomial spaces. For each output pair, evaluate the regularized training least-squares objective at 17 equally spaced normalized rotation angles in $[0,\pi/2]$. Before evaluating the objective at any angle, rescale the incoming rotation coefficients at each hidden node if its range bound exceeds 0.99, bringing that bound down to 0.99. Refine the best grid angle within the interval bounded by its neighboring grid angles (clipped to $[0,\pi/2]$ at the endpoints), using the same objective. Accept the refined angle only if it lowers the objective. This angle-selection rescaling is separate from the margin of $10^{-6}$ applied before SLSQP. The common-output variant fits each of five diagonal pairs from its selected angle and four equally spaced fixed angles on the same interval, endpoints included. The other variants use one fitted start for each of the 25 output pairs. Select the pair and state by validation RMSE.
2. **Fit with the output pair fixed.** Use four steps of four nonlinear fits each. In the adaptive variants, visit the four hidden edges in sequence and try the four alternative spaces on the current edge. Initialize each replacement by projecting the current edge function onto the new basis by least squares on 501 equally spaced points in $[-1,1]$. In the fixed-polynomial variant, keep the hidden spaces and perturb the first-layer coordinates with Gaussian draws scaled by `0, 0.015, 0.03, 0.06` at each step. Compare the four candidates with the incumbent by validation RMSE and retain the incumbent on an exact tie with it. Keep five states: the incoming state and the retained state after each step.
3. **Revisit the output pair or restart.** The common-output variant fits each of the five diagonal pairs from each of the five saved states. The two variants that revisit a separate output pair screen the five states for each of the 25 pairs by solving a regularized training least-squares problem with the first layer fixed and ranking the states by validation RMSE. This costs 125 additional linear solves per variant; each pair then gets one nonlinear fit from its best state. The fixed-output variant keeps its selected pair and fits from each saved state with Gaussian perturbation scales `0, 0.005, 0.015, 0.03, 0.06` in the first-layer coordinates. The final state from stage 2 is included in the final comparison by validation RMSE and retained on an exact tie with it.

Each variant accounts for 66 nonlinear fits per split (`25 + 16 + 25`). The initial fits for diagonal pairs are reused in stage 1; the two variants with separately chosen hidden-edge spaces and separately chosen output spaces also share their stage-2 fits. Shared fits are executed once and counted for each variant that uses them.

**Final output refit.** With the hidden functions and output pair fixed, use jump-penalty weights `0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2`. At zero weight, retain the previously selected ridge-regularized output coefficients; for positive weights, refit the output coefficients on the training data. For Table 6 and Figure 6, compute the coverage correction for every candidate, including zero, and select the first weight that minimizes squared validation RMSE plus that correction. The correction compares 512 validation points with 6,400 unlabeled centers of an $80\times80$ grid. Both sets are grouped by which hidden coordinates, if any, fall outside their training ranges. Each group sum of the inverse-Gram quadratic form is divided by the size of its full set, and only positive grid-minus-validation differences contribute, scaled by the residual variance estimated from the zero-weight candidate's training residual sum of squares. See the [weight grid], [fixed-state refit], and [coverage calculation].

[initial-point adjustment]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear-slsqp/fit_slsqp.py#L62-L73
[trial extension]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear-slsqp/fit_slsqp.py#L31-L44
[evaluation and selection]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear-slsqp/fit_slsqp.py#L78-L124
[solver settings]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear-slsqp/fit_slsqp.py#L144-L150
[implementation]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear-slsqp/run.py#L101-L198
[weight grid]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear/tail_regularizer.py#L5
[fixed-state refit]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear/tail_regularizer.py#L22-L44
[coverage calculation]: https://github.com/EgorkaKulikov/minimal-kan/blob/b167492d22fbc27ccd48da85ae5302ee30d70477/experiments/adaptive-multilayer/nonlinear/coverage.py#L8-L35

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
