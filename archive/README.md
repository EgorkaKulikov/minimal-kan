# Archive

Material kept for the record. Nothing here is used by the package, the tests or the reproduction of the
ML paper; files were moved here with `git mv` (history: `git log --follow <path>`). Old → new paths:
[`experiments/PATHS-MOVED.md`](../experiments/PATHS-MOVED.md).

| Path | What it is |
|---|---|
| `experiments/scripts/`, `experiments/raw/`, `experiments/figures/` | experiments E1–E3, E6, E7, E9–E11 of the first study of the layer, not used by the ML paper, with their data, figures and generators (`make_tables.py`, `make_figures.py`) |
| `experiments/raw/*.superseded` | raw files replaced by later runs (suffix = commit of the replacement) |
| `experiments/raw/probe*.txt` | logs of exploratory probes whose scripts were not kept |
| `experiments/tables/` | LaTeX compile checks of the old tables |
| `experiments/rerun/`, `experiments/rerun-logs/`, `experiments/rerun2/` | drivers and logs of the two re-runs on later code; the re-run data themselves are in `experiments/paper-ml/<E>/raw/` |
| `experiments/grant_kan/scouts/` | exploratory scouts before the protocols of the ML paper were frozen |
| `experiments/grant_kan/T-ML-4/` | experiment T-ML-4 (cost versus grid size), not used by the paper |
| `docs/kan2/plans/`, `docs/kan2/reports/` | frozen plans and result reports of the `kan2` experiments (in Russian); scripts read the plans from here |
| `tests/` | standalone diagnostics (`diag_*.py`, `v2_baseline_gap.py`), not collected by pytest |
