# Experiments — AGENTS.md

Rules for working under `experiments/`, including runs launched through `bench/`.
These rules add to the root `AGENTS.md` and take precedence for files in this subtree.

## Archived results are read-only

- Treat saved data, result tables, figures and the records of the original runs
  (configs, logs, revision info) as immutable by default.
- **Never** edit, overwrite, rename, reformat or "clean up" archived outputs.
- Write trial and exploratory calculations to a separate scratch directory or a new,
  clearly named run directory. Never write them into an existing archived run.

## Name the operation you are doing

State which of these you performed; they are not interchangeable:

- **Recompute** — regenerate a table or figure from archived data; nothing is
  retrained or re-evaluated.
- **Partial rerun** — re-execute a subset of the original calculations.
- **Full reproduction** — re-execute the whole experiment under the original
  conditions.

A recomputed table is not a reproduction, and a partial rerun is not a full one.

## When it becomes a new experiment

If the data, the metric, the compute budget, the baselines or the comparison
conditions change, this is a **new experiment**, not a reproduction of the original
one. Label it as new and keep the original results intact alongside it.

## Record for every new run

- repository revision (commit hash, and a note if the tree was dirty);
- configuration used: config file and any overrides;
- which calculations were actually executed and which were reused;
- where the results are stored.

## Runs through `bench/`

- Before launching, check where `bench/` writes its outputs and confirm the
  destination is a new location, not an archived run.
- Compare the effective configuration with the archived one. Any difference makes
  the run a new experiment, and the difference must be recorded.
- Do not assume a run reproduces the original because the command line looks similar.

## Boundaries

- **Always**: write new outputs to a new location, label the operation, record
  revision, configuration, executed calculations and result paths.
- **Ask first**: anything that would modify or delete an archived run, or change the
  metric, budget or comparison setup of an existing experiment.
- **Never**: overwrite archived data or tables, present a recomputation or a partial
  rerun as a reproduction, report a run you did not actually execute.