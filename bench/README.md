# minimal-kan-bench

Experiment base of the `minimal-kan` repository: one experiment = one directory
`experiments/<name>/` with `PROTOCOL.md`, `config.yaml`, `analysis.yaml` and `results/`.
Everything that runs an experiment (training loop, rival methods, statistics, tables,
provenance) lives here in one copy; experiments only declare what to run.

```
pip install -e .            # the library
pip install -e bench        # this package; provides the `mkbench` command
mkbench list                # registered tasks, methods, targets, metrics and experiments
mkbench run experiments/<name>/config.yaml --workers 4
mkbench analyse experiments/<name>
mkbench verify experiments/<name>          # re-run the analysis, compare with results/
mkbench resample experiments/<name> --cells 4 --seeds 1   # re-train a sample, compare with raw
```

See `docs/experiments.md` in the repository root.
