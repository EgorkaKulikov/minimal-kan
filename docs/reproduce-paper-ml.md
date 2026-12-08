# Reproducing the current ML paper

This guide corresponds to the standalone, ten-section paper **without supplementary
materials**. It distinguishes its current four tables and two figures from older
experiment tables retained for provenance. Everything below starts at the repository
root. No manuscript checkout is needed.

## One offline command: current tables and figures

Install the source and analysis environment as in [installation.md](installation.md).
Then choose an output directory that does not yet exist and is outside this checkout:

```bash
python -B tools/reproduce_paper_ml.py --out ../paper-ml-output
```

The command checks the three current-paper addenda, replays all 80 saved networks,
recalculates the uniform descriptive analysis from saved errors, and renders:

- `tables/table-{1,2,3,4}.{json,csv,tex}`: unrounded values, printable values and English captions;
- `figures/figure-{1,2}.{json,csv,pdf,png}`: plotted arrays, filters, units and rendered figures;
- `verification/`: the numerical replay/reanalysis reports and execution logs;
- `provenance.json`: source identities, package versions and input SHA256 hashes;
- `ARTIFACTS.sha256`: hashes of every output file other than the manifest itself.

It **does not** fit new coefficients, train models, tune spaces, measure time, download
anything, or invoke TeX. Stored forecasting results need neither the ETT CSV files nor
Time-Series-Library/TimeKAN. Rendering uses Matplotlib's noninteractive Agg backend.
Use normal Python, not `python -O`: the retained verification scripts use assertions.
The saved-data unified-analysis wrapper uses a portable subprocess controller with a
120-second deadline. The complete route has been checked on macOS; Windows execution
has not been runtime-tested. Optional fresh fitting and training commands have separate
POSIX requirements, documented in their packages.

The JSON/CSV values, not pixel-identical historical PDFs, are the numerical reproduction
targets. Font layout and PDF metadata can vary across Matplotlib versions. TeX files
are generated table environments, usable in a normal LaTeX document without compiling
anything during reproduction. Output directories are never overwritten.

## Which records generate each current output?

| Current paper item | Source and calculation | Protocol distinction |
|---|---|---|
| Table 1, common versus independent spaces, section 6.1 | [Historical n=10 raw data](../experiments/heterogeneous-edges/results/raw/) and [validation-selected n=20 addendum](../experiments/heterogeneous-edges/paper-n20-validation/) | The n=10 common space is selected on the evaluation points. At n=20 both choices use the same independent validation data, 9 common and 81 paired candidates, then one final test evaluation without refitting. Do not mix in the older n=20 table. |
| Table 2, coefficient counts, section 7.1 | [Uniform descriptive reanalysis](../experiments/param-efficiency/paper-unified-analysis/) of [saved error curves](../experiments/param-efficiency/results/raw/L/) | This subsequent analysis applies the same censoring/missing-data rules to all methods, including Chebyshev. It is not the historical `mkbench` analysis. Lower-bound medians are printed with `>=`, rounded **down**, not as exact medians. `P` counts expansion coefficients, not every trainable parameter. |
| Table 3, two-layer networks, section 8.1 | [80 validation-selected models and histories](../experiments/structure-classes/paper-validation80/) | Two targets, four variants, ten seeds, architecture [2,2,1], 1200-epoch cap. States are chosen by validation before the global seal and test evaluation. The older `table-e16-l2` is test-selected and is not this table. Quartiles are also exported in JSON/CSV; the printed table matches the paper's medians. |
| Table 4, forecasting, section 8.2 | [Forecasting raw results](../experiments/forecasting-calendar-edges/results/raw/full.jsonl) | Median MSE across ten seeds for type1/10-epoch A-D and DLinear runs, eight dataset/horizon cells. No cosine20 supplementary runs or as-reported baselines are inserted. |
| Figure 1, input derivatives, section 6.4 | [Stored derivative results](../experiments/input-derivatives/results/raw/full.jsonl) | Median of five seeds per cell. Panel (a) shows +/-5% detuning. Panel (b) uses the **ratio of median errors**, not the median of seedwise ratios; the error is normalized by the maximum absolute target derivative. |
| Figure 2, edge timing, section 7.2 | [Stored timing records](../experiments/edge-evaluation-cost/results/raw/time12c.jsonl) | Curves use the stored median of 30 wall-time repetitions, converted from seconds to milliseconds. Dotted crossover locations are separately recomputed from **minimum** forward+backward times. They are upper bounds where smaller planned sizes were rejected as noisy. |

### Timing is a cost-proxy experiment

Reproducing the stored approximately 12-fold median cost ratio is **not** a new check
that every exact timed feature configuration reaches the requested approximation error.
The sizes were selected from least-squares error curves, rounded to feasible nodes, and
used to time representative kernels with newly initialized coefficients. For some
baselines the representations differ: timed Chebyshev uses tanh rather than the LSQ
affine input map, timed Fourier uses a fixed frequency rather than a selected period,
and RBF width settings differ. A two-input minimal-spline timing representative can
also substitute the coordinate with the greatest transcendental-operation cost.
See [MIGRATION.md](../experiments/edge-evaluation-cost/MIGRATION.md).

Thus saved timings and their analysis can be reproduced, but this route does not certify
matched accuracy for the exact timed bases. No coefficients are refitted and no
unfavorable cases are dropped to preserve the historical speedup. Any future matched-
accuracy control must be a separate, explicitly frozen experiment. The historical
minimum-based ratio and wall-median sensitivity are distinct statistics.

The representative-family rule is retained in
[`_t12c_plan.py`](../bench/src/minimal_kan_bench/suites/timing_e/_t12c_plan.py): modal
family among saved selections at the chosen size, alphabetical ties, first saved
shape in that family; for multiple inputs the most transcendental coordinate determines
the cost class. This bookkeeping is not an extra selection by measured speed.

## Run the three new checks separately

Every output argument must name a **new external** directory:

```bash
python -B experiments/heterogeneous-edges/paper-n20-validation/verify.py --output ../n20-replay
python -B experiments/structure-classes/paper-validation80/verify.py --output ../validation80-replay
python -B experiments/param-efficiency/paper-unified-analysis/run.py --verify --output ../uniform-analysis
```

The first command replays all 81 retained coefficient vectors on shared validation
points, verifies both argmins, and recalculates the selected test errors without solving
a new least-squares problem. The second safely loads one tensor-only archive containing
the 80 selected states, checks their tensor digests and all 49-point validation histories,
and recalculates validation/test errors and eight groups. It does not train or select
models anew. The third executes the frozen aggregation controls and reanalyses the
already published raw error curves. Canonical digests check every accepted numerical
field, including all 1680 seed-level results; the repository stores only the compact
accepted summary, not another copy of the complete derived analysis.

### What is retained, and what is deliberately not duplicated?

Each package has `PROTOCOL.md`, `PROVENANCE.md`, `accepted-results.json`,
`compact-provenance.json` and `ARTIFACTS.sha256`. The original numerical acceptance
is separate from validation of this compact publication layout. Original source and
review hashes remain attributed to the original experiment; they are not presented
as checksums of the reserialized compact files.

- **n20:** one compressed shared-data/coefficient archive and one compact scan/result
  record. No 81 per-candidate prediction archives are needed: replay computes them.
- **validation80:** one safely loadable selected-state archive, shared arrays, validation
  histories and compact per-cell results/tensor identities. Initial and unselected final
  weights, per-epoch training-loss logs, progress logs and stored predictions are omitted.
  Replay computes predictions from the retained states. It retains the validation-only
  argmins, global selection-before-test ordering, quartiles and 60/80 budget-edge result.
- **uniform analysis:** the existing raw curves are reused. Only code, accepted summary
  and canonical hashes of the complete numerical fields are added. Full derived output
  is generated in the caller's output directory, never committed as another raw dataset.

The full earlier publication export remains unchanged in its historical revision
`170cd021ed1b71f58ffa61bd61d5eebec13e26b3`; it is not required by any command here.
The compact data are a new derivative, not a byte-identical copy of that entire export.
No external data archive or download is required for the default offline route.

The standalone uniform-analysis command also freezes its actual numerical-source,
registry and public wrapper identities. Its controller and worker share a sealed
contract, recheck it before computation/publication and record the actual identities
in both raw analysis and verification output. It does not depend on the outer
renderer to detect mid-run changes.

## Revisions and archives

- The numerical source of these addenda is
  **`4f5f0d1ea2be8d155c6e345e569e6f92ce4ee3e2`**. Its numerical source-file fingerprints
  are preserved and checked against actual execution sources. The only permitted
  difference is the exact PR #2 `layer.py` fix registered in
  [`source-compatibility.json`](../tools/paper_ml/source-compatibility.json), which
  preserves the paths used by these addenda. Unknown changes to that file and
  changes to any other frozen file are rejected. The `v2.1.0` tag is an earlier library snapshot and is not
  silently moved or used as the current runner revision.
- The current rendering/replay commands belong to the subsequent commit containing this
  guide. Record `git rev-parse HEAD`; `provenance.json` records that revision when `.git`
  exists. A copied source archive works too and reports `runner_revision: null`.
- `runtime_source_identity` records all actual source hashes and their digest, the
  compatibility entry used (if any), and the actual Git revision when available.
  A fresh run using the registered fix is not described as an original-source run;
  its results still require independent acceptance.
- Original source identities and current wrapper identities serve different purposes.
  The addenda retain original-source/acceptance hashes and explicit compact-derivative
  provenance; they do not depend on a particular local folder, virtual environment or
  private manuscript repository.

## Remaining controls and historical analyses

These routes preserve the original protocols and results. They are not substitutes for
current Tables 1-4. `mkbench verify` recalculates analysis from saved records, **not**
training or timing. Install the bench package for the `mkbench` command.

| Current-paper evidence | Retained package |
|---|---|
| Exact representation and coefficient fitting | `lsq-accuracy-ceiling`, `direct-vs-gradient` |
| Shape mismatch, estimation and joint optimization | `shape-tolerance`, `shape-estimation` |
| EP/ET transfer and independently checked saved statuses | `ep-et-transfer`; `python experiments/ep-et-transfer/rq2-archive/verify_archive.py` |
| Training time and Gram-matrix conditioning | `training-time`, `basis-stability` |
| Derivative errors and their controls | `input-derivatives` |
| Historical depth/residual controls | `identity-cost-depth`, `multidim-ceiling`, `structure-classes` |
| Local errors away from features (a short current-paper observation) | `python experiments/param-efficiency/paper-locality/reproduce.py --out ../locality-output` |

For example:

```bash
mkbench verify shape-estimation
mkbench verify input-derivatives
mkbench verify edge-evaluation-cost
mkbench verify forecasting-calendar-edges
```

Historical depth/residual series selected states by test error and remain **preliminary**;
the new validation80 addendum fixes only its two-target two-layer comparison. It does not
retroactively validate every older depth series. The new comparison also retains the
negative result favoring cubic B-splines and the fixed-budget, high-variability limitation.

`continual-drift`, `trained-edge-structure`, and `trained-edge-structure-rest` remain in
the research archive but are **not sections of the current paper**. Historical
supplementary tables/figures are not required to reproduce the standalone paper. The
old uniform-rule exception, original inferential results and original timing analysis
remain available rather than being overwritten by the subsequent descriptive analysis.

## Integrity, optional fresh runs and external data

```bash
python tools/data_manifest.py --check --strict
```

This checks listed raw JSON/JSONL and optional ETT files; missing external ETT data are
reported as absent, not a failure. The three addenda are outside that legacy manifest's
raw-path coverage. Their own `ARTIFACTS.sha256`, compact provenance and source manifests cover NPZ,
PT, validation histories, code and metadata and are checked by the commands above. The renderer
also writes an output SHA256 manifest. No generated experiment index is edited by hand.

Fresh fitting/training commands are deliberately **not** invoked by the quick route.
The n20 and validation80 package READMEs describe explicit optional `run.py` commands.
These make new records, can depend on numerical platform and take longer; they do not
replace the preserved experiment or promise bit-identical optimizer trajectories.
Full historical runs and resampling are described in [reproduce.md](reproduce.md).

Only new forecasting runs need the pinned external code and original ETT data. They
are not needed to regenerate Table 4 or its raw-record analysis. No ETT data are
redistributed. Third-party licensing and installation are in
[installation.md](installation.md), [LICENSE](../LICENSE), [bench/LICENSE](../bench/LICENSE)
and [NOTICE](../NOTICE.md).

## Tri-KAN test-accuracy comparison (thermal task)

The test-accuracy comparison of MS-KAN against B2-KAN and Tri-KAN (81 and 297
least-squares solves) on the damped-oscillation thermal task is archived in
[experiments/tri-kan-comparison](../experiments/tri-kan-comparison/README.md).
Preserved selection and test records (`select-01/results.json`,
`test-01/results.json`, `test-01/frozen-selection.json`) are the source of the
paper's table; `run_fit.py select` / `run_fit.py test` regenerate them against the
Tri-KAN upstream at revision `b50f9df`. Per-point prediction arrays are regenerated
by those runs and are not redistributed.
