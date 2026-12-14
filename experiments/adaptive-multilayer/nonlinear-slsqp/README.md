# ML-R41: nonlinear multilayer search with SLSQP

This is the fresh ML-R41 series for Table 6, Figure 5 and the accompanying
numerical comparisons. It does not rerun or replace the historical
[`nonlinear`](../nonlinear/) experiment. It uses the archived schedule and
regularization helpers, not the archived fitted models or result files.

## Read the reference results (no fitting)

From the repository root:

```sh
P=experiments/adaptive-multilayer/nonlinear-slsqp
(cd "$P/reference" && shasum -a 256 -c outputs.sha256)
cat "$P/reference/table-6.csv"
```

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

## Run a fresh series

Reference platform: macOS 15.5 arm64, Python 3.12.4, NumPy 2.5.2, SciPy 1.18.1,
Torch 2.13.0. The commands below use POSIX process groups and require the pinned
Python and wheels; numerical identity is not promised on a different platform.
Use a fresh checkout (no bytecode caches under `src/`). The scripts import the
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
