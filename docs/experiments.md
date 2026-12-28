# Experiments

The experiment runner lives in `bench/` and is run from the checkout, not installed. It depends on the
library (`minimal_kan.basis`, `nn`, `fit`, `baselines`); the library never imports it. An experiment only
**declares** what to run; the training loop, the rival methods, the statistics, the tables and the
provenance are in `bench/` in one copy ([architecture.md](architecture.md)). Experiments do not import
each other and contain no code imported by the bench.

```
pip install -e ".[bench]"          # library and experiment runner dependencies
python bench/mkbench.py list                      # tasks, methods, targets, metrics, experiments (with aliases)
```

For pykan or efficient-kan, follow the [external baseline setup](installation.md#external-baselines).

All experiments with their aliases and task types: [experiments/INDEX.md](../experiments/INDEX.md).

## Layout

```
experiments/<name>/
  PROTOCOL.md      question, hypothesis, outcome rule, budget -- written BEFORE the run
  config.yaml      everything that parametrises the run
  analysis.yaml    how raw records become a result (declarative; kind = a registered analysis)
  MIGRATION.md     how the stored results were checked against the implementation that produced them
  results/
    raw/                    stored records: runs.jsonl of python bench/mkbench.py run, or the stored files of the original run
    raw/PROVENANCE-*.json   one per launch stage that schedules jobs (commit, diff, versions, command, config)
    reference/              outputs that the analysis is compared with but does not produce (with SHA256)
    analysis.json           written by python bench/mkbench.py analyse
    tables/                 written by python bench/mkbench.py analyse
```

Names describe the content (`param-efficiency`); short identifiers used in papers are `aliases`
(`T-ML-12`), and every command accepts them. A file used by several experiments is stored once, in the
`results/raw/` of one owner, and referenced from the others as `../<owner>/results/raw/...`.

`PROTOCOL.md`, `MIGRATION.md` and the `PROVENANCE-*.json` files are records: the paths and code they name
are those of the run they describe and can be found in the git history (tag `pre-cleanup-2026-11`).

## PROTOCOL.md

Fix before the first full run, and do not edit afterwards (amend with a dated section):
the question; the hypothesis; the cells (method x target x factors) and seeds; the budget; the
outcome rule (metric, `ours`, rivals, band, alpha); the number of cells needed for the sign test to
be able to decide (`stats.min_wins_sign_test(n)`: n = 12 needs 10 wins, n <= 5 can never reach
p < 0.05); what result would refute the hypothesis.

## config.yaml

```yaml
name: param-efficiency
aliases: [T-ML-12]
description: error per parameter of minimal-spline KAN vs global and polynomial bases
task: regression
task_params: {n_train: 1000, n_test: 2000, n_val: 200, widths: [1, 1]}
methods:
  - {name: minimal-kan, label: T, params: {family: T, gamma: 3.0, n: 8}}
  - {name: minimal-kan, label: B, params: {family: B, n: 8}}
  - {name: chebyshev-kan, label: cheb, params: {n_basis: 10}}
  - {name: bspline-kan, label: cubicB, params: {grid_size: 7, order: 3}}
  - {name: mlp, params: {depth: 2, budget: 60}}
targets: [f_T, runge, mixed]
seeds: {data: 20261001, init: {range: [1, 11]}}     # separate streams: data / init [/ batch]
budget: {steps: 20000, lr: 1.0e-2, check_every: 50, checkpoints: [5000]}
stop: {metric: val, tol: 1.0e-12}
metrics: [rmse_test, rmse_train, n_params]
```

Rules enforced on load (errors name the field): names must exist in the registries; method labels
are unique; `stop.metric: test` is refused unless `legacy_stop_on_test: true` (reproduction of a
published run only); `stop.metric: val` with a tolerance needs `n_val > 0`.

`legacy_stop_on_test: true` (under `stop`, or under `task_params` for the multidimensional training of
`approx_e`) makes the TEST error the selection criterion: the reported result is the minimum of the test error
over the checks, so it is optimistically biased.  It exists only to reproduce the published runs that were
made this way (multidim-ceiling, identity-cost-depth, structure-classes); new experiments select on a
validation split and evaluate the test error once, at the selected state.

Rivals come only from the registry (`minimal_kan.baselines`, external efficient-kan / pykan):
no experiment defines its own copy of a rival.  A fair comparison includes a tuned MLP and, when
the claim is about a basis, the same basis inside an MLP-like model as a control.

## analysis.yaml

```yaml
metric: rmse_test
aggregate: median          # over seeds in a cell
ours: T                    # r = E_rival / E_ours per cell
rivals: [B, cheb, cubicB, mlp]
band: [0.8, 1.25]          # equivalence band
alpha: 0.05
```

Verdict per rival (`stats.outcome`): win / loss by the two-sided sign test of log r over cells
(p < alpha), equivalence if the median CI lies in `band`, otherwise "difference not established";
reported with `min_wins` (power) and `prob_superiority`.

## Commands

```
python bench/mkbench.py run <name|alias|config.yaml> --workers 4    # resumes: finished jobs are skipped (see below)
python bench/mkbench.py analyse <name>                              # results/analysis.json + tables/
python bench/mkbench.py verify <name>                               # re-analyse stored raw, compare (rtol 1e-6, verdicts exact)
python bench/mkbench.py verify --all                                # every experiment: numbers and verdicts (rtol 1e-12, atol 1e-14)
python bench/mkbench.py resample <name> --cells 4 --seeds 1         # re-train a sample of stored jobs, compare metrics
```

For computational jobs, the number of runner workers does not change the numerical results.
Timing experiments (`task: timing`) require `run --workers 1`: concurrent jobs change the measurement
conditions. This does not change the configured number of threads within a timing block.
Timing metrics are machine-dependent: `resample` does not compare them; `verify` compares stored
timing results within a factor (`--timing-ratio`, default 3; `--no-check-timing` to skip).

Resuming: a successful row must match the cell, seed, config hash (`job_hash`) and execution
fingerprint (`execution_hash`). The config hash covers the method, target, factors, task and
`task_params`, data seeds, budget, stop rule and metrics. The execution fingerprint also covers the
Python sources of the imported library and bench, versions of runtime and optional computational
dependencies (including VCS commits when available), and the task's file inputs. This includes the ETT CSV read by the selected external checkout and its forecasting
code, EC1 inputs to EC2/EX1, and files used to derive the timing plan. Continual training fingerprints
its selected state, not the whole result journal. The runner completes the planned selection jobs
before scheduling training and passes their resolved states to the training workers. If the selection
job is outside the plan, training requires an explicit archived state. Inputs are snapshotted for each
launch; don't edit source or data files during a run. Replacing an input at its old path invalidates live resume.
Timing runs also fingerprint the measurement host and thread environment: continuing on a different
host starts a new generation rather than combining its measurements with the previous one.
Only one `run` may write to a given journal at a time; a second launch is rejected.
Each launch that schedules jobs writes a unique `PROVENANCE-<utc>-<run_id>[-<phase>].json` beside
the journal. Selection and training phases of a continual run use separate files with the same `run_id`.
New rows record the filename in `provenance`; keep those files with the journal. Older rows need no
provenance link. The stamp records code origins and file digests; the directory containing the YAML
is not the source repository. Rows without an execution fingerprint are still readable by analysis
and offline `verify`, but cannot be used to skip live jobs.

`run`, `resample`, and the analysis used by `verify` share the current plan. Each `run` selects
one execution fingerprint per runnable cell, even when every job is already done. This selection
is stored beside the journal in `runs.jsonl.execution-<config>.json`. `analyse` and `verify` use it
without reading live inputs, so keep the selection file with a stamped journal. Selected live
cells never fall back to archived or unstamped rows, even if the run is incomplete. Offline analysis
without a selection and archive-only cells continue to use their stored rows. `resample` checks the actual
current inputs before re-running a stamped record; a mismatch cannot count as a comparison. A successful
record takes precedence over a later error for the same key. In forecasting, baselines with `recompute_baselines: false` remain available for analysis but
are not scheduled by `run`. If `resample` selects one, it reports why it cannot be rerun and exits
nonzero. `resample` also fails on an empty sample or when any selected key has no result. A stale
record alone does not count as a comparison; if the journal also contains a matching successful row
for that key, it is used instead.

`verify` checks timing results as follows: values such as `seconds` or `s_per_epoch` must agree with the
stored ones within the factor `--timing-ratio` (default 3) in either direction; `--no-check-timing` ignores
them.  Provenance fields are never compared.

`verify` re-analyses the stored raw data; it does not run the code that produced them. A change in the
library or in a suite's computation is not seen by `verify` (or `verify --all`): it is seen by the resample /
golden tests, which run only on the reference platform (table below).

## Writing a new experiment

1. Write `PROTOCOL.md` (question, hypothesis, cells, seeds, budget, outcome rule, refutation).
2. Write `config.yaml` with registered names only. If the task type, a method, a target or a metric does
   not exist, add it: generic pieces to the bench core, family-specific ones to a suite
   (`bench/src/minimal_kan_bench/suites/<family>/`); code shared by two suites goes to
   `minimal_kan_bench.common`.
3. Write `analysis.yaml` (`kind:` a registered analysis; the generic one is shown above).
4. `python bench/mkbench.py run`, then `python bench/mkbench.py analyse`; commit `results/`.
5. Add `bench/tests/test_<name>.py`: the config resolves and covers the stored records; `python bench/mkbench.py analyse`
   on the stored raw reproduces `results/analysis.json` (and the verdicts); a quick resample of a few cells.

### Adding a method, target, metric or task

```python
from minimal_kan_bench.registry import register

@register("method", "my-kan", doc="one line shown by python bench/mkbench.py list")
def _my_kan(widths, *, n=8, **params):          # -> torch.nn.Module, input (N, widths[0])
    ...
```

Task types implement `tasks.base.Task` (`cells()`, `run_cell(cell, seed) -> {"metrics": ..., ...}`);
analysis kinds are registered with `minimal_kan_bench.analysis.register_analysis(kind, analyse, tables)`.

## What the tests check

| Check | Where | Runs in CI |
|---|---|---|
| config is valid, plan covers the stored records; config methods / targets / seeds = the jobs that run | `bench/tests/test_<name>.py`, `test_review_v2_suites_layout.py` | yes |
| analysis of the stored raw = `results/analysis.json` (numbers rtol 1e-12, verdicts exact) | same, and `python bench/mkbench.py verify --all` | yes |
| rendered tables byte for byte | tests marked `reference_platform` | no |
| re-training a sample of stored jobs (`test_quick_resample*`, `test_resample*`) | marked `reference_platform` automatically | no |
| comparison with golden fixtures of the library | marked `reference_platform` automatically (`conftest.py`) | no |

Rendered tables print rounding-level numbers to the last digit, and re-training amplifies the last-bit
differences between BLAS / libm / torch builds. These checks hold only on the reference platform that
produced the stored data (macOS arm64, torch 2.13, `requirements-paper.lock.txt`); CI runs everything else.
Consequently CI (tests + `verify --all`) protects the analysis of the stored data and the platform-independent
properties of the code, not the numbers a re-run of a suite would produce; run
`pytest -m reference_platform` on the reference machine after changing computational code.
See [reproduce.md](reproduce.md).
