# Reproducing the MS-KAN manuscript

This guide is for reviewers of **Minimal splines in Kolmogorov–Arnold networks: choice of the generating space on each edge**, manuscript v6 (the conceptual reorganization of v4.1). It covers Sections 3.4, 5 and 6 and Tables 2–6. The numerical experiments and their reference records have not changed. All targets are synthetic; no external datasets, GPU, or private manuscript files are required.

For manuscript v4/v4.1: Table 2 (common/independent spaces) is now Table 3; Table 3 (coefficient counts) is now Table 2. Former Sections 7, 8.1, 8.2 and 8.3 are now Sections 5.3, 3.4, 6.1 and 6.2, respectively. The commands below apply to both versions.

## 1. Source and environment

The library version is `v2.1.0`. The experiments and their reference results are in the later source snapshot `c6a38f91d4ae9b5fad591af295dabd96abc4c181`. The older library tag alone does not contain all the experiments.

Use a terminal on Linux or macOS. Copy this guide before checking out the numerical snapshot.

```sh
git clone https://github.com/EgorkaKulikov/minimal-kan.git
cd minimal-kan
git checkout c6a38f91d4ae9b5fad591af295dabd96abc4c181
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e . -e bench
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO="$PWD"
OUT="$(mktemp -d)"
echo "$OUT"
```

For the earlier reference environment, see [installation.md](installation.md) and [requirements-paper.lock.txt](../requirements-paper.lock.txt). The later experiments were tested on Linux CPU with Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5 and SciPy 1.17.0. If using that environment instead, install those dependencies plus mpmath, PyYAML and Matplotlib, and set `PYTHONPATH="$REPO/src:$REPO/bench/src"` rather than installing the editable packages with their newer declared minimum versions.

Use normal Python (not `python -O`). Commands below start at the repository root and write into fresh directories under `$OUT`. Keep the reference records unchanged. Reproduction is numerical, not necessarily bit-for-bit across platforms.

## 2. Check the published results

Start here before launching the longer fresh experiments.

| Manuscript | Reference results |
| --- | --- |
| Section 3.4: basis conditioning | [Stored tables and numerical results](../experiments/basis-stability/results/) |
| Section 5.1, Table 2: coefficients for specified accuracy | [Accepted summary](../experiments/param-efficiency/paper-unified-analysis/reference/accepted-summary.json), [raw error curves](../experiments/param-efficiency/results/raw/L/full.jsonl) |
| Section 5.2, Table 3: common and independent spaces | [Selected configurations and errors](../experiments/heterogeneous-edges/paper-n20-validation/reference/scan.json) |
| Section 5.3, Table 4: oscillatory/thermal problem | [Confirmatory CSV](../experiments/section7-controls/confirmatory_results.csv), [initial CSV](../experiments/section7-controls/initial_results.csv), [summary](../experiments/section7-controls/summary.json) |
| Section 6.1, Table 5: structured two-layer network | [All 60 evaluations and summary](../experiments/adaptive-multilayer/pilot/rotation_10/results.json) |
| Section 6.2, Table 6: nonlinear two-layer network | [All 1100 evaluation records](../experiments/adaptive-multilayer/nonlinear/reference/results.csv), [selected states](../experiments/adaptive-multilayer/nonlinear/reference/primary_selected.jsonl), [audit summary](../experiments/adaptive-multilayer/nonlinear/reference/audit_summary.json) |

**Section 3.4.** Recompute the numerical analysis from saved basis-stability records:

```sh
python -m minimal_kan_bench.cli verify experiments/basis-stability
```

For fresh basis range checks see [the current-implementation instructions](../experiments/basis-stability/current-implementation/README.md).

**Table 2.** Reanalyse the retained curves (no new fitting):

```sh
python -B experiments/param-efficiency/paper-unified-analysis/run.py --output "$OUT/coefficients"
python - "$OUT/coefficients/analysis.json" <<'PY'
import json, math, sys
from pathlib import Path
actual = [r for r in json.loads(Path(sys.argv[1]).read_text())["summary"] if r["method"] == "B"]
reference = [r for r in json.loads(Path("experiments/param-efficiency/paper-unified-analysis/reference/accepted-summary.json").read_text())["summary"] if r["method"] == "B"]
assert len(actual) == len(reference) == 2
for a, b in zip(actual, reference):
    for key in ("method", "eps", "W", "L", "T", "X", "n", "median_status"):
        assert a[key] == b[key], key
    for key in ("median_lower", "median_upper"):
        assert math.isclose(a[key], b[key], rel_tol=1e-10, abs_tol=1e-12), key
    print(a)
PY
```

Only the quadratic polynomial comparator (method B) is used in Table 2. Expected win/loss/tie counts are 8/0/4 and 10/0/2; median ratios are approximately 1.18 and 1.50 at tolerances 1e-3 and 1e-5. This numerical comparison verifies the manuscript's two summary rows, not every historical field hash. For strict verification on the original reference platform, add `--verify` to the reanalysis command. To repeat selected fits, use `mkbench resample param-efficiency --cells 8 --steps 3 --seeds 1` with the installed bench package. The full sweep is described in the [experiment protocol](../experiments/param-efficiency/PROTOCOL.md) and [general reproduction guide](reproduce.md); run it only in a disposable checkout to preserve the published raw curves.

**Table 3.** Replay the 81 candidate coefficient vectors and independently refit all candidates on the stored training points; select on validation and evaluate only the selected models on test points:

```sh
python experiments/adaptive-multilayer/pilot/verify_portable.py --repo "$REPO" --out "$OUT/n20"
```

See the `n20` entry in `portable_verification.json`. The expected selected pairs are (H2, H2) and (T2, H2), with relative test errors about 2.56e-5 and 2.20e-15 respectively. The script also replays an older 80-model experiment that is not Table 5 of this manuscript. The standalone [strict replay](../experiments/heterogeneous-edges/paper-n20-validation/README.md) is available for the original environment; exact floating-point equality can fail on other platforms.

The Table 3 portable check, Table 2 saved-data reanalysis and two B-summary comparisons, and Section 3.4 verification have been checked on the Linux environment above.

## 3. Recompute the training experiments

These commands perform fresh fitting with the original split schedules. They require more time than the saved-result checks. Keep every planned split, including unfavorable results, and compare numerically with the reference files in Section 2.

### Section 5.3 / Table 4

```sh
python experiments/section7-controls/run.py --repo "$REPO" --out "$OUT/section7-confirm"
python experiments/section7-controls/run.py --repo "$REPO" --out "$OUT/section7-first" --first-series
```

The confirmatory run generates the ten splits reported in Table 4; the initial run is the separate ten-split series. Each produces `results.json`, the choices fixed before testing, and the independent least-squares check. Compare medians, quartiles and paired wins with the committed summary. [Experiment instructions](../experiments/section7-controls/README.md).

### Section 6.1 / Table 5

```sh
python experiments/adaptive-multilayer/pilot/rotation_pilot.py --repo "$REPO" --out "$OUT/rotation"
```

Compare the 60 evaluations and summary in the new `results.json` with `rotation_10/results.json`. [Experiment instructions](../experiments/adaptive-multilayer/pilot/README.md).

### Section 6.2 / Table 6

This is the longest experiment: twenty splits and 3860 nonlinear fits. Run the frozen protocol and both independent audits:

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

Compare the new `reference/results.csv` and `summary.json` with the committed results. Table 6 uses the rows with `rule=coverage`, `kind=jump` and modes `alternating_common_output`, `alternating_fixed_hidden`, `alternating_all`, `frozen_output_budget`. Expect 80 primary evaluations (four models across twenty splits). All other controls and refit paths are retained. The audits check the saved choices and numerical predictions independently. Equal limits on nonlinear starts do not imply equal computation time. [Experiment instructions](../experiments/adaptive-multilayer/nonlinear/README.md).

The later exploratory transfer and pooled-start investigations are not part of this manuscript. The guide does not require reproducing them or any historical forecasting or timing experiment.
