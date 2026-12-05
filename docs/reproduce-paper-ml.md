# Reproducing the ML paper results

This guide covers the experiments reported in:

> E. Kulikov, A. Makarov, *Kolmogorov–Arnold networks with minimal-spline edges: matching the edge space to the target.*

The stored experimental data originate from **v2.1.0**, commit
`6b8064fae75898316fc09feddc9a4dde9599c030`. This guide and the recovered
locality/RQ2 supplements belong to the subsequent repository revision that
contains them. Use that revision for the commands below; the historical
`v2.1.0` tag is unchanged. Record `git rev-parse HEAD` with any new run.

Repository access is currently restricted. Access for reviewers and readers
will be arranged by the authors before submission; a GitHub URL alone does
not provide access to a private repository.

## Installation

From the repository root, use Python 3.12 and install the library and experiment
base from this same checkout:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-paper.lock.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/pip install --no-deps -e bench
```

The general installation and forecasting setup are documented in
[`docs/installation.md`](installation.md). Forecasting additionally uses the
pinned Time-Series-Library/TimeKAN checkouts and patches described there; the
ETTh1/ETTm1 data are external inputs and are not redistributed by this
repository.

## Stored-analysis checks

The following commands re-run the analysis on the stored raw records and compare
the resulting analysis with the committed result. They do **not** retrain models,
repeat historical training trajectories, or perform a fresh timing run.

```bash
# After the editable installs above; no PYTHONPATH workaround is needed.
export PATH="$PWD/.venv/bin:$PATH"
mkbench verify --all
```

This checks all 29 stored experiment packages, including the 18 used in the
paper. The map below identifies the paper-specific subset. A package can
also be checked separately, for example:

```bash
mkbench verify experiments/heterogeneous-edges
mkbench verify experiments/input-derivatives
```

The stored-analysis checks for the paper packages report
`identical within rtol=1e-06`; the numerical tolerance is defined by the
experiment verification command. The data
manifest check reported 369 files OK, with no mismatch, missing, absent, or
unlisted files:

```bash
.venv/bin/python tools/data_manifest.py --check
.venv/bin/python tools/data_manifest.py --check --strict
```

A successful `verify` means that the stored raw records reproduce the stored
analysis within the stated tolerance. It is an analysis check, not a fresh
scientific rerun. It does not by itself verify editable installation, the full
pytest suite, external forecasting setup, or PDF/LaTeX table regeneration.

## Results and experiment map

| Paper block | Repository experiment | What the check covers | Scope and limitations |
|---|---|---|---|
| Different spaces on different edges: E12 | `heterogeneous-edges` | Matched versus shared spaces, the 49-candidate scan and 81-pair validation selection | Distinct from T-ML-12 below; the manuscript inline example also uses the stable-formula revision described in the Supplementary |
| Exact-representation controls: E0 | `lsq-accuracy-ceiling` | Stored matching-space least-squares matrix and shape scan | Rounding-level results depend on the evaluation frame; see MIGRATION.md |
| Shape estimation: E8 | `shape-estimation` | Data-based shape selection, gains and joint-gradient controls | The legacy joint-gradient control retains its original model-selection rule |
| Conditioning and stability: E15 | `basis-stability` | Stored Gram conditioning and historical checks; current-implementation range regression is separate | See [current-implementation](../experiments/basis-stability/current-implementation/README.md) for the stable range scan; the historical analysis is preserved |
| Training time: E14 | `training-time` | Stored training cost and accuracy thresholds | Main-text ranges use raw/rerun2-E14-tdef (six threads); the single-thread control uses raw/rerun2-E14-t1. The committed historical timing table is not the source of those ranges |
| Identity representation and depth: E5b | `identity-cost-depth` | Identity approximation and the depth-dependent gain | Deep training trajectories are platform-sensitive |
| Multidimensional ceilings: E5 | `multidim-ceiling` | Additive, separable and compositional controls | Stored outcomes are distinct from the learned-edge admission experiment |
| Architecture classes and seed spread: E16 | `structure-classes` | One-layer ceilings and two-layer variation | Distinct from T-ML-3 admission; see the migration comparison rules |
| Direct solve versus gradients: E13 | `direct-vs-gradient` | Stored direct-solve/training comparisons | Use rerun2 ranges in analysis, not the older reference timing table; timings are machine-dependent |
| Parameters, accuracy, global baselines: T-ML-12 | `param-efficiency` | Stored raw-to-analysis results and T-ML-12 tables | Rank-deficient outcomes are interpreted using MIGRATION.md; E12 is the separate heterogeneous-edges experiment |
| Computational cost | `edge-evaluation-cost` | Stored cost analysis | Timing is stored, not freshly measured; selection and optimizer-step costs are excluded; calibration is about 0.1 s |
| Forecasting | `forecasting-calendar-edges` | Stored CalendarKAN, DLinear, supplementary cosine and selected own baseline runs | Main transformer constants are as reported. Stored DLinear and selected iTransformer/TimeKAN reruns are own runs; migration verification is not a new training run of any of them |
| Continual learning | `continual-drift` | Stored/migrated analysis and tables | These are stored/migrated outcomes, not newly trained trajectories |
| Structure/admission | `trained-edge-structure` and `trained-edge-structure-rest` | Stored six-target admission outcome | The negative admission outcome is stored/migrated; do not quote trajectory-sensitive run-level RMSE with excessive precision |
| EP/ET transfer | `ep-et-transfer` | Outcome-level stored analysis and `tab_tml8.tex` | The table is covered; long Adam trajectories are not claimed bitwise reproducible |
| Input derivatives | `input-derivatives` | Stored T-ML-6 analysis, derivative tables, and supplementary L=2 records | `verify` checks stored analysis; descriptive L=2 values remain trajectory-sensitive and are not a fresh training rerun |
| Shape tolerance | `shape-tolerance` | Stored E4 tolerance analysis and raw records | This is a stored outcome-level check, not a new training run; keep its legacy protocol lineage explicit |

## Independent RQ2 archive and locality tables

The independent RQ2 package, including the saved models and the two failed
checks, is in
[`experiments/ep-et-transfer/rq2-archive`](../experiments/ep-et-transfer/rq2-archive/README.md).
Its standard-library checker verifies archive integrity, IDs and saved status
counts without loading model checkpoints or importing PyTorch:

```bash
python3 experiments/ep-et-transfer/rq2-archive/verify_archive.py
```

The saved statuses are ET 15/15 and EP 13/15, with two explicit failures.
They are not a claim that all 30 cases pass a fresh training replay.

The regional/locality analysis is a separate addendum to param-efficiency:
[`paper-locality/RECOVERY.md`](../experiments/param-efficiency/paper-locality/RECOVERY.md).
It uses the existing raw records, not newly fitted models:

```bash
python3 experiments/param-efficiency/paper-locality/reproduce.py --out /path/to/new/locality-output
```

The output directory must be new. The checker distinguishes exact numerical
analysis and table rows from captions/legend differences between the recovered
historical generator and the edited manuscript. It does not silently overwrite
reference data. See RECOVERY.md for the presentation differences.

The separate historical `fig_tml8.pdf` is not used by the current paper and
is not an output of the T-ML-8 table pipeline. Restoring it is not required
to check the reported results.

## Full runs (optional and expensive)

A full run is not required to verify the stored paper results. If a new run is
needed, use the experiment-specific protocol and configuration first:

```bash
# Example only: this starts new computations rather than checking stored data.
EXPERIMENT=experiments/heterogeneous-edges
mkbench run "$EXPERIMENT" --workers 4
mkbench analyse "$EXPERIMENT"
```

Full training, timing, forecasting, and resampling commands can take hours and
may require the reference platform or external forecasting data. Do not start a
full run merely to make the archive appear symmetric; record a new provenance
stamp and compare the resulting claims with the stored results.

## Experiment documentation

Each retained experiment documents its protocol, configuration, migration
notes, stored results, and provenance in its directory. Start with:

- [`docs/reproduce.md`](reproduce.md) — general reproduction levels and data manifest;
- [`experiments/INDEX.md`](../experiments/INDEX.md) — experiment names and scopes;
- [`experiments/heterogeneous-edges/PROTOCOL.md`](../experiments/heterogeneous-edges/PROTOCOL.md);
- [`experiments/lsq-accuracy-ceiling/PROTOCOL.md`](../experiments/lsq-accuracy-ceiling/PROTOCOL.md);
- [`experiments/shape-estimation/PROTOCOL.md`](../experiments/shape-estimation/PROTOCOL.md);
- [`experiments/basis-stability/PROTOCOL.md`](../experiments/basis-stability/PROTOCOL.md);
- [`experiments/training-time/PROTOCOL.md`](../experiments/training-time/PROTOCOL.md);
- [`experiments/identity-cost-depth/PROTOCOL.md`](../experiments/identity-cost-depth/PROTOCOL.md);
- [`experiments/multidim-ceiling/PROTOCOL.md`](../experiments/multidim-ceiling/PROTOCOL.md);
- [`experiments/structure-classes/PROTOCOL.md`](../experiments/structure-classes/PROTOCOL.md);
- [`experiments/direct-vs-gradient/PROTOCOL.md`](../experiments/direct-vs-gradient/PROTOCOL.md);
- [`experiments/param-efficiency/PROTOCOL.md`](../experiments/param-efficiency/PROTOCOL.md);
- [`experiments/edge-evaluation-cost/PROTOCOL.md`](../experiments/edge-evaluation-cost/PROTOCOL.md);
- [`experiments/forecasting-calendar-edges/PROTOCOL.md`](../experiments/forecasting-calendar-edges/PROTOCOL.md);
- [`experiments/continual-drift/PROTOCOL.md`](../experiments/continual-drift/PROTOCOL.md);
- [`experiments/trained-edge-structure/PROTOCOL.md`](../experiments/trained-edge-structure/PROTOCOL.md);
- [`experiments/trained-edge-structure-rest/PROTOCOL.md`](../experiments/trained-edge-structure-rest/PROTOCOL.md);
- [`experiments/ep-et-transfer/PROTOCOL.md`](../experiments/ep-et-transfer/PROTOCOL.md);
- [`experiments/input-derivatives/PROTOCOL.md`](../experiments/input-derivatives/PROTOCOL.md);
- [`experiments/shape-tolerance/PROTOCOL.md`](../experiments/shape-tolerance/PROTOCOL.md).

