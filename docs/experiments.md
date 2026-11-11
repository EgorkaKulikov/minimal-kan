# Writing an experiment

The experiment base is the separate package `bench/` (`minimal_kan_bench`, command `mkbench`).
It depends on the library (`minimal_kan.basis`, `nn`, `fit`, `baselines`); the library never imports
it.  An experiment only **declares** what to run; the training loop, the rival methods, the statistics,
the tables and the provenance are in `bench/` in one copy.  Experiments do not import each other and do
not edit `sys.path`.

```
pip install -e ".[dev,bench]"     # library
pip install -e bench              # experiment base, provides `mkbench`
mkbench list                      # tasks, methods, targets, metrics, experiments
```

## Layout

```
experiments/<name>/
  PROTOCOL.md      question, hypothesis, outcome rule, budget -- written BEFORE the run
  config.yaml      everything that parametrises the run
  analysis.yaml    how raw records become a result (declarative)
  analysis.py      optional: analyse(records, spec) -> dict, only if analysis.yaml is not enough
  results/
    raw/runs.jsonl          one line per (cell, seed) job
    raw/PROVENANCE-*.json   one per launch (commit, dirty flag, diff, versions, command, config)
    analysis.json
    tables/                 comparisons.md, comparisons.tex, cells.md
```

Names describe the content (`param-efficiency`), former IDs go to `aliases` (`T-ML-12`);
`mkbench run T-ML-12` resolves aliases.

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
mkbench run <name|alias|config.yaml> --workers 4    # resumes: finished (cell, seed) jobs are skipped
mkbench analyse <name>                              # results/analysis.json + tables/
mkbench verify <name>                               # re-analyse stored raw, compare (rtol 1e-6, verdicts exact)
mkbench resample <name> --cells 4 --seeds 1         # re-train a sample of stored jobs, compare metrics
```

Every job is a pure function of (config, cell, seed): results do not depend on `--workers`.  Timing
metrics (`timing.*`) are machine-dependent and are not compared by `verify` / `resample`.

## Adding a method, target, metric or task

Register it in `bench/src/minimal_kan_bench/` with the decorator:

```python
from minimal_kan_bench.registry import register

@register("method", "my-kan", doc="one line shown by mkbench list")
def _my_kan(widths, *, n=8, **params):          # -> torch.nn.Module, input (N, widths[0])
    ...
```

Task types implement `tasks.base.Task` (`cells()`, `run_cell(cell, seed) -> {"metrics": ..., ...}`).
`regression` is implemented; `forecasting`, `ode`, `timing` and `continual` are interfaces until their
experiments move.
