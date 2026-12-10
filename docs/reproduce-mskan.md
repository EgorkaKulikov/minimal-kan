# Reproducing the MS-KAN manuscript

This guide is for reviewers of **Minimal splines in Kolmogorov–Arnold networks: choice of the generating space on each edge**, manuscript v6 (the conceptual reorganization of v4.1). It covers Sections 3.4, 5 and 6 and Tables 2–6. The existing synthetic experiments and their reference records have not changed. Section 4 additionally documents the compact additive real-data study, including the Concrete results in Mini-KAN v23 (Section 5.5, Table 7 and Figure 6). The synthetic experiments require no external datasets; the real-data replay uses two pinned public CSV mirrors. No GPU or private manuscript files are required.

For manuscript v4/v4.1: Table 2 (common/independent spaces) is now Table 3; Table 3 (coefficient counts) is now Table 2. Former Sections 7, 8.1, 8.2 and 8.3 are now Sections 5.3, 3.4, 6.1 and 6.2, respectively. The commands below apply to both versions.

## 1. Source and environment

The library version is `v2.1.0`. The experiments and their reference results are in the later source snapshot `c6a38f91d4ae9b5fad591af295dabd96abc4c181`. The older library tag alone does not contain all the experiments.

Use a terminal on Linux or macOS. Copy this guide before checking out the numerical snapshot.

```sh
git clone https://github.com/EgorkaKulikov/minimal-kan.git
cd minimal-kan
GUIDE_REV=$(git rev-parse HEAD)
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
  python export_reference.py --repo "$REPO" --runs "$RUN" --out "$RUN/reference"
)
```

Compare the new `reference/results.csv` and `summary.json` with the committed results. Table 6 uses the rows with `rule=coverage`, `kind=jump` and modes `alternating_common_output`, `alternating_fixed_hidden`, `alternating_all`, `frozen_output_budget`. Expect 80 primary evaluations (four models across twenty splits). All other controls and refit paths are retained. The audits check the saved choices and numerical predictions independently. Equal limits on nonlinear starts do not imply equal computation time. [Experiment instructions](../experiments/adaptive-multilayer/nonlinear/README.md).

The later exploratory transfer and pooled-start investigations are not part of this manuscript. The guide does not require reproducing them or any historical forecasting or timing experiment.

## 4. Real-data regression: compact additive follow-up

This study was merged in [PR #14](https://github.com/EgorkaKulikov/minimal-kan/pull/14), experiment snapshot `2587bbdaf94617d955c9da558d3e6c64b4b4546e`. See the [frozen protocol](../experiments/real-data-regression/compact/PROTOCOL_RESERVE.md), [full study](../experiments/real-data-regression/compact/README.md), and [pre-test selection seal](https://github.com/EgorkaKulikov/minimal-kan/commit/ab6d553eaf1cfeeaee4f2aaaa1daab48d0f998a4). This is a reserved-group evaluation on pinned CSV mirrors, not yet verified against the original UCI archives. Report both datasets and all planned comparisons; the exploratory pilot and earlier nonlinear pilot are not independent confirmation.

### 4.1. Saved results (no data download or fitting)

Use a checkout containing this updated guide and its two verification helpers, not the older synthetic snapshot. If you followed Section 1, create a separate worktree from the guide revision captured before checkout:

```sh
git -C "$REPO" worktree add --detach "$OUT/real-data-checkout" "$GUIDE_REV"
cd "$OUT/real-data-checkout"
D="$PWD/experiments/real-data-regression"
C="$D/compact"
node "$C/verify_reserve.mjs"
```

Alternatively start in a fresh clone containing this guide and set `D` and `C` as above, with `OUT="$(mktemp -d)"`. Node.js with ES module support is required (no npm dependencies). The checker recomputes summaries from all 300 unique outer evaluations in ten cells and checks the original pre-test seal, counts, weights, spaces, medians, pooled RMSE, paired relative improvements and solve counts against the committed summary. This verifies arithmetic and record consistency, not predictions.

Primary raw-input jump-penalty results (median outer-fold RMSE, Concrete in MPa and CCPP in MW):

| Dataset | Intervals | Stored coefficients | B2 | Common | Independent | Refined trig | Independent vs common wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Concrete | 2 | 32 | 7.9924 | 7.3603 | 7.4571 | 7.9635 | 1/5 |
| Concrete | 3 | 40 | 7.7971 | 7.2959 | 7.1938 | 7.8443 | 5/5 |
| CCPP | 2 | 16 | 4.3268 | 4.2903 | 4.2895 | 4.2925 | 5/5 |
| CCPP | 3 | 20 | 4.2738 | 4.2736 | 4.2634 | 4.2738 | 4/5 |

For Concrete with 40 coefficients, median paired improvements relative to B2/common/refined trig are 4.99%/1.55%/2.39%; pooled improvements are 3.38%/1.67%/2.67%. These are distinct statistics. Common wins four of five folds at 32 coefficients. CCPP gains against common are less than 0.1% pooled. Log-age and ridge sensitivities, including reversals, are part of the full summary. Folds are dependent; wins are descriptive. Equal coefficient counts do not imply equal search effort.

**Mini-KAN v23, Table 7 (Concrete).** In the JSON printed by `verify_reserve.mjs`, use the `table` entries with `cell` equal to `concrete/2/jump/raw` and `concrete/3/jump/raw`. Read `medians` in this column order: `b2`, `common`, `independent`, `trig_common`, `trig_grid`, `trig_refined`. Round the medians to four decimal places. The two rows have 32 and 40 stored coefficients, respectively.

**Mini-KAN v23, Figure 6 (Concrete).** From the same checkout, export the matrix of generating spaces displayed in the figure (requires `jq`):

```sh
jq -r '.groups[]
  | select(.dataset == "concrete" and .n == 3 and .kind == "jump" and .transform == "raw")
  | .arms.independent.spaces | to_entries[] | [(.key + 1), .value[]] | @tsv' \
  "$C/reference/reserve_summary.json"
```

The first column is the fold number (1–5); the remaining columns are cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate and age, in that order. The plot displays `EP-` and `EP+` as E− and E+; `H1`, `H2` and `T2` keep their family labels. To verify the common-space choice mentioned in the caption, replace `.arms.independent` with `.arms.common`: all entries are `EP-`. The command exports the plotted data, not the typeset PDF; it does not fit any models.

### 4.2. Download the exact input mirrors

```sh
DATA="$OUT/real-data-inputs"
mkdir "$DATA"
curl -fL --retry 2 'https://raw.githubusercontent.com/ashanaka/Combined-Cycle-Power-Plant/f7e8f796be2af3cdb8c3ea48904aec7f5d3e4acf/dataSet.csv' -o "$DATA/ccpp.csv"
curl -fL --retry 2 'https://raw.githubusercontent.com/HansenHan/ML_UCI_Concrete_Compressive_Strength/105792bdae94c122f7e5bab77d1085f00c840e7b/Concrete_Data.csv' -o "$DATA/concrete.csv"
test "$(git hash-object "$DATA/ccpp.csv")" = e1ce541fbb298951827e86081148615ce0e83e3b
test "$(git hash-object "$DATA/concrete.csv")" = 97cc8ffa7e0f128e0cc46ad25be1329d3beb2912
```

Keep the original row order and bytes. The runner accepts the original headers/BOM. The hashes identify the pinned Git blobs, not the original UCI files. Dataset citations: [CCPP, DOI 10.24432/C5002N](https://doi.org/10.24432/C5002N) and [Concrete, DOI 10.24432/C5PK67](https://doi.org/10.24432/C5PK67), CC BY 4.0. CCPP's five original sheets are permutations of the same measurements, not independent samples. The reserved groups contain 7,178 CCPP rows and 704 Concrete rows; Concrete excludes 43 quarantined rows linked to pilot recipes. Do not replace the mirrors or indices with a new random split.

### 4.3. Replay all saved predictions and independent QR checks

```sh
(
  set -e
  RUN="$OUT/real-data-replay"
  mkdir "$RUN"
  for d in concrete ccpp; do
    if [ "$d" = concrete ]; then
      REF="$D/reference/concrete_groups_tol1.json"
    else
      REF="$D/reference/mirror_ccpp.json"
    fi
    for f in 0 1 2 3 4; do
      node "$C/reserve_fast.mjs" evaluate "$d" "$DATA/$d.csv" "$REF" "$f" \
        "$C/reserve_selected/${d}_${f}.json" "$RUN/${d}_${f}.json"
    done
  done
  node "$C/verify_reserve.mjs" --results "$RUN"
)
```

The replay uses the ten sealed selections and train-only normalization, without tuning; all 300 outer evaluations are recomputed and independently checked using augmented Householder QR. Compare all metrics and selected spaces/weights, excluding runtime; QR discrepancies must remain within the runner's tolerance. The stored maximum standardized prediction discrepancy is about 1.892e-10. All 300 records were replayed with exact metric agreement in the follow-up verification environment. Cross-platform agreement need only be numerical.

### 4.4. Fresh nested training (all selections before any evaluation)

```sh
(
  set -e
  SEL="$OUT/real-data-fresh-selected"
  RUN="$OUT/real-data-fresh-results"
  mkdir "$SEL" "$RUN"
  for d in concrete ccpp; do
    if [ "$d" = concrete ]; then REF="$D/reference/concrete_groups_tol1.json"
    else REF="$D/reference/mirror_ccpp.json"; fi
    for f in 0 1 2 3 4; do
      SCRIPT=reserve_fast.mjs
      if [ "$d" = concrete ] && [ "$f" = 0 ]; then SCRIPT=reserve.mjs; fi
      node "$C/$SCRIPT" fit "$d" "$DATA/$d.csv" "$REF" "$f" - "$SEL/${d}_${f}.json"
    done
  done
  # Keep all ten selection records before the evaluation loop.
  for d in concrete ccpp; do
    if [ "$d" = concrete ]; then REF="$D/reference/concrete_groups_tol1.json"
    else REF="$D/reference/mirror_ccpp.json"; fi
    for f in 0 1 2 3 4; do
      node "$C/reserve_fast.mjs" evaluate "$d" "$DATA/$d.csv" "$REF" "$f" \
        "$SEL/${d}_${f}.json" "$RUN/${d}_${f}.json"
    done
  done
  node "$C/verify_reserve.mjs" --results "$RUN"
)
```

This reproduces the historical solver schedule, including the original first Concrete fold. The accelerated solver was checked on 9,387 validation scores with maximum difference 8.43e-11 and identical selections and coefficients; see [parity](../experiments/real-data-regression/compact/reserve_selected/fast_parity.json). The selection JSON files contain all candidate validation paths and fold plans. Retain them even if a different platform produces a near-tie selection or a verifier failure; investigate, do not discard unfavorable results. A fresh run is substantially more expensive than replay.

### 4.5. Native Python checks and optional exploratory pilot

From the real-data checkout root, use the compatible Python environment described in Section 1 (reference Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu; use the checkout's source via PYTHONPATH). Set `PYTHONPATH="$PWD/src"` and the single-thread environment variables from Section 1. The native checks require no data download:

```sh
python "$C/pilot/native_basis_check.py" "$C/reference/native_basis_fixture.json" "$OUT/native-basis-audit.json"
python "$C/pilot/native_prediction_check.py" "$C/reference/native_prediction_fixture.json" "$OUT/native-prediction-audit.json"
```

Expected: 84 grid/space combinations, 3,640 rounded basis/jump entries, four selected network states at six probes each. This is not a complete independent Python retraining of the reserve.

The exploratory Concrete pilot is optional for checking the primary table. To reproduce its inputs exactly from the pinned mirror, without needing the separately archived raw pilot:

```sh
node "$C/prepare_pilot.mjs" "$DATA/concrete.csv" "$OUT/compact-pilot-data"
for seed in 720001 720002; do
  python "$C/pilot/run.py" --data "$OUT/compact-pilot-data" --out "$OUT/compact-pilot-$seed" --seed "$seed"
done
```

The input helper restores the historical row order and verifies all three SHA-256 hashes before writing 150/77/56 rows. Compare the resulting 600 outer metrics with [pilot metrics](../experiments/real-data-regression/compact/pilot/pilot_metrics.csv) and [pilot summary](../experiments/real-data-regression/compact/pilot/pilot_summary.json). The earlier 126-coefficient nonlinear pilot and its unfavorable outcomes remain [separately documented](../experiments/real-data-regression/README.md); they do not establish a two-layer advantage.

The original data provenance check, a compute-matched comparison, and broader external validation remain outstanding. Do not describe this frequency-refined comparator as the exact original Tri-KAN optimizer, or infer a coefficient reduction at a fixed accuracy threshold from these results.
