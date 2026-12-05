# Checking the ML paper's reported results

This document is for a reader who wants to check whether the numerical claims in
*Kulikov, Makarov, and Shishin, “Kolmogorov–Arnold networks with minimal-spline edges:
matching the edge space to the target”* are supported by the stored experiment
records. It is not a claim that every historical training trajectory can be
replayed bit for bit, and it is not a proof of mathematical correctness or
scientific novelty.

## Five-minute route

Start with the row closest to the claim you want to inspect. Every row gives one
read-only command and links the four places to inspect: protocol, stored raw
records, stored analysis, and printed output or limitation.

| Question in the paper | Experiment and command | Raw records | Analysis | Table/output | Limitation |
|---|---|---|---|---|---|
| Do different edges benefit from different spaces? (E12) | `mkbench verify experiments/heterogeneous-edges` | [raw](../experiments/heterogeneous-edges/results/raw/) | [analysis](../experiments/heterogeneous-edges/results/analysis.json) | [tables](../experiments/heterogeneous-edges/results/tables/) | [protocol](../experiments/heterogeneous-edges/PROTOCOL.md) |
| Does matching the space reduce parameters? (T-ML-12) | `mkbench verify experiments/param-efficiency` | [raw](../experiments/param-efficiency/results/raw/) | [analysis](../experiments/param-efficiency/results/analysis.json) | [tables](../experiments/param-efficiency/results/tables/) | [migration](../experiments/param-efficiency/MIGRATION.md) |
| Are input derivatives accurate? (T-ML-6) | `mkbench verify experiments/input-derivatives` | [raw](../experiments/input-derivatives/results/raw/) | [analysis](../experiments/input-derivatives/results/analysis.json) | [tables](../experiments/input-derivatives/results/tables/) | [migration](../experiments/input-derivatives/MIGRATION.md) |
| Is an edge cheaper at a matched accuracy? (T-ML-12c) | `mkbench verify experiments/edge-evaluation-cost` | [raw](../experiments/edge-evaluation-cost/results/raw/) | [analysis](../experiments/edge-evaluation-cost/results/analysis.json) | [tables](../experiments/edge-evaluation-cost/results/tables/) | [protocol](../experiments/edge-evaluation-cost/PROTOCOL.md) |
| Is the locality effect present away from peaks and breaks? (T-ML-12L) | `NEW_OUTPUT_DIR=/path/to/new/locality-output
python3 experiments/param-efficiency/paper-locality/reproduce.py --out "$NEW_OUTPUT_DIR"` | existing [raw](../experiments/param-efficiency/results/raw/L/) | generated in the new output directory | [recovery notes](../experiments/param-efficiency/paper-locality/RECOVERY.md) | recovered pipeline; no new model fitting |
| Do calendar-edge arms change forecasting results? (T-ML-11) | `mkbench verify experiments/forecasting-calendar-edges` | [raw](../experiments/forecasting-calendar-edges/results/raw/) | [analysis](../experiments/forecasting-calendar-edges/results/analysis.json) | [tables](../experiments/forecasting-calendar-edges/results/tables/) | [protocol](../experiments/forecasting-calendar-edges/PROTOCOL.md) |
| What happens under continual drift? (T-ML-13) | `mkbench verify experiments/continual-drift` | [raw](../experiments/continual-drift/results/raw/) | [analysis](../experiments/continual-drift/results/analysis.json) | [tables](../experiments/continual-drift/results/tables/) | [protocol](../experiments/continual-drift/PROTOCOL.md) |
| Do trained edges pass the structural admission test? (T-ML-3) | `mkbench verify experiments/trained-edge-structure && mkbench verify experiments/trained-edge-structure-rest` | [main raw](../experiments/trained-edge-structure/results/raw/) | [main analysis](../experiments/trained-edge-structure/results/analysis.json) | [main tables](../experiments/trained-edge-structure/results/tables/) | [protocol](../experiments/trained-edge-structure/PROTOCOL.md) |
| What is the EP/ET transfer result? (T-ML-8) | `mkbench verify experiments/ep-et-transfer` | [raw](../experiments/ep-et-transfer/results/raw/) | [analysis](../experiments/ep-et-transfer/results/analysis.json) | [tables](../experiments/ep-et-transfer/results/tables/) | [migration](../experiments/ep-et-transfer/MIGRATION.md) |
| Does the independent RQ2 check reproduce its saved statuses? | `python3 experiments/ep-et-transfer/rq2-archive/verify_archive.py` | [archive README](../experiments/ep-et-transfer/rq2-archive/README.md) | checker output | saved archive | checks integrity/counts; does not train models |

The stable IDs are aliases used in the paper and in the repository. The
experiment names are the commands and directories a reader should use.

## What these commands do not do

> **Important.** `mkbench verify` re-runs analysis on stored raw records. It does
> not retrain models, replay historical optimizer trajectories, or perform a
> fresh timing campaign. Forecasting baselines marked “as reported” are not
> recomputed by this guide. The timing result is stored. The locality and RQ2
> commands check saved data or rebuild analysis from saved data; they do not
> constitute new scientific training. `mkbench resample` and full runs are
> optional, more expensive checks described below.

## Install the exact revision

The stored data originate from `v2.1.0` (`6b8064fae75898316fc09feddc9a4dde9599c030`). The guide and recovered addenda are in the subsequent repository revision containing this file. Use the commit printed in the paper or record the current revision with `git rev-parse HEAD`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-paper.lock.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/pip install --no-deps -e bench
export PATH="$PWD/.venv/bin:$PATH"
```

Forecasting additionally needs the pinned Time-Series-Library/TimeKAN setup and
external ETTh1/ETTm1 data; see [installation](installation.md). Those data are
not redistributed here.

## First checks

```bash
mkbench verify --all
python tools/data_manifest.py --check --strict
```

At the verified snapshot these checks report 29/29 identical analyses and 369
listed files present with no mismatch, missing, absent, or unlisted files. A
failure means that the checkout or environment differs from the verified
snapshot; it is not silently ignored.

## How to read a result

For each claim, follow this chain:

```text
paper sentence → experiment PROTOCOL → results/raw → results/analysis.json → results/tables → MIGRATION/limitation
```

A stored analysis is the primary reproducibility object here. Raw records and
analysis are versioned; table generation may have presentation-only differences
in recovered historical addenda. The experiment's `MIGRATION.md` records such
cases rather than hiding them.

### Label glossary

- **E0/E4/E8/E12/E13/E14/E15/E16:** accuracy ceilings, shape tolerance, shape estimation, heterogeneous edges, direct-vs-gradient, training time, stability, and architecture/seed controls.
- **T-ML-6:** input derivatives; **T-ML-8:** EP/ET transfer; **T-ML-11:** forecasting; **T-ML-12:** parameter efficiency; **T-ML-12c:** evaluation cost; **T-ML-12L:** locality; **T-ML-13:** continual drift.
- **T-ML-3:** trained-edge structural admission; **RQ2:** the independent saved-model check described in the archive README.

The full 18-package map is retained below for readers who need every control.

## Full experiment map

The repository contains 29 experiments; the following 18 packages are the ones
used by the paper or its supporting checks. The descriptions answer “what was
measured?”; the protocol and migration links answer “under which conditions?”.

| Block | Package | Stored check and limitation |
|---|---|---|
| E0 exact-representation control | `lsq-accuracy-ceiling` | stored least-squares analysis; see [protocol](../experiments/lsq-accuracy-ceiling/PROTOCOL.md) |
| E4 shape tolerance | `shape-tolerance` | stored outcome; [protocol](../experiments/shape-tolerance/PROTOCOL.md) |
| E8 shape estimation | `shape-estimation` | data-based and trainable-shape controls; [protocol](../experiments/shape-estimation/PROTOCOL.md) |
| E12 heterogeneous edges | `heterogeneous-edges` | 49-candidate scan and 81-pair selection; [protocol](../experiments/heterogeneous-edges/PROTOCOL.md) |
| E15 stability | `basis-stability` | stored conditioning plus separate current-grid regression; [protocol](../experiments/basis-stability/PROTOCOL.md) |
| E14 training time | `training-time` | stored timing; machine-dependent; [migration](../experiments/training-time/MIGRATION.md) |
| E5b identity/depth | `identity-cost-depth` | stored identity and depth outcomes; [protocol](../experiments/identity-cost-depth/PROTOCOL.md) |
| E5 multidimensional ceilings | `multidim-ceiling` | stored additive/separable/compositional controls; [protocol](../experiments/multidim-ceiling/PROTOCOL.md) |
| E16 structure classes | `structure-classes` | stored one-/two-layer controls; [protocol](../experiments/structure-classes/PROTOCOL.md) |
| E13 direct versus gradient | `direct-vs-gradient` | stored comparison; [protocol](../experiments/direct-vs-gradient/PROTOCOL.md) |
| T-ML-12 parameter efficiency | `param-efficiency` | stored raw-to-analysis results; [protocol](../experiments/param-efficiency/PROTOCOL.md) |
| T-ML-12c cost | `edge-evaluation-cost` | stored timing, no fresh timing; [protocol](../experiments/edge-evaluation-cost/PROTOCOL.md) |
| T-ML-11 forecasting | `forecasting-calendar-edges` | stored own arms and as-reported baselines; [protocol](../experiments/forecasting-calendar-edges/PROTOCOL.md) |
| T-ML-13 continual drift | `continual-drift` | stored/migrated outcomes; [protocol](../experiments/continual-drift/PROTOCOL.md) |
| T-ML-3 structure | `trained-edge-structure` + `trained-edge-structure-rest` | stored six-target admission; [protocol](../experiments/trained-edge-structure/PROTOCOL.md) |
| T-ML-8 EP/ET transfer | `ep-et-transfer` | outcome-level stored table; [migration](../experiments/ep-et-transfer/MIGRATION.md) |
| T-ML-6 derivatives | `input-derivatives` | stored analysis; L=2 remains trajectory-sensitive; [migration](../experiments/input-derivatives/MIGRATION.md) |
| T-ML-12L locality | `paper-locality` addendum | rebuilds three table bodies from saved raw; [recovery](../experiments/param-efficiency/paper-locality/RECOVERY.md) |

## Independent RQ2 and locality addenda

```bash
python3 experiments/ep-et-transfer/rq2-archive/verify_archive.py
NEW_OUTPUT_DIR=/path/to/new/locality-output
python3 experiments/param-efficiency/paper-locality/reproduce.py --out "$NEW_OUTPUT_DIR"
```

The first command checks archive integrity, IDs, saved checkpoint hashes, and
status counts without loading checkpoints or importing PyTorch. The second
rebuilds the locality analysis and table bodies from saved raw records into a
new output directory. It does not fit new models. The recovered generator and
the manuscript may differ in captions or legends; `RECOVERY.md` documents that
presentation-only distinction.

The historical `fig_tml8.pdf` is not used by the current paper and is not
regenerated by the T-ML-8 table pipeline.

## Optional checks

```bash
mkbench resample param-efficiency --cells 8 --seeds 1
pytest -q
```

`resample` compares a sample of recomputed jobs with stored records. Full
training, timing, forecasting and resampling can take minutes or hours and may
require external data or a reference platform. Do not treat a fresh run as a
replacement for the stored provenance; record its commit and configuration.

## Tests, data integrity and licenses

```bash
python tools/data_manifest.py --check --strict
pytest -q
```

The complete reproduction levels are described in [docs/reproduce.md](reproduce.md).
Third-party licenses are listed in [LICENSE](../LICENSE), [bench/LICENSE](../bench/LICENSE),
and the relevant `third_party/*/LICENSE` files. Institutional context is in
[NOTICE](../NOTICE.md).
