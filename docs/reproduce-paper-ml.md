# Reproducing the ML paper

E. Kulikov, A. Makarov. *Kolmogorov–Arnold networks with minimal-spline edges: matching the edge space
to the target* (manuscript in preparation). Every experiment of the paper lives in
`experiments/paper-ml/<id>/` with its scripts, raw results (`raw/`), generated tables and a provenance
record. Shared drivers are in `experiments/paper-ml/common/` and `src/minimal_kan/bench/grant_bench/`;
the LaTeX generators in `experiments/paper-ml/paper_gen/`. Protocols were frozen before the full runs.

Environment: [installation.md](installation.md). All commands below are run from the repository root
with the venv interpreter (`.venv/bin/python`, written `python` below).

## 1. Tables and figures from the stored raw data

No training is needed; all targets together take about 12 s.

```bash
python tools/reproduce_paper.py --list              # paper item -> run, raw data, provenance, analysis, generator
python tools/reproduce_paper.py --target T-ML-12c   # one experiment
python tools/reproduce_paper.py --target all        # every target with an analysis step
python tools/reproduce_paper.py --target all --manuscript <paper>/manuscript/generated   # also compare with the manuscript copies
```

`--target` reruns the analysis and the generator of an experiment on the committed raw data, writes into
a temporary directory (or `--out DIR`) and compares every output with the stored copy. It never starts a
full run: it prints the command instead. Outcomes (win / loss / equivalence / difference not
established / not testable) are taken from the analysis JSON; generators never recompute them.

## 2. Experiments

| Exp. | Directory | Full run | Analysis → generator | In the paper |
|---|---|---|---|---|
| T-ML-6 | `T-ML-6/` | `python experiments/paper-ml/T-ML-6/run_tml6_deriv.py --mode full --nproc 3`; supplement: `run_tml6_supp.py --mode supp` | `analyse_tml6.py` → `raw/analysis.json`, `tables/`; `gen_tml6_paper.py OUT` | derivatives with respect to the input |
| T-ML-8 | `T-ML-8/` | `python experiments/paper-ml/T-ML-8/run_tml8_ep_et.py --mode full`; controls: `--mode controls` | `analyse_tml8.py` | space selected from data (EP/ET); one layer of mixed families |
| T-ML-12 | `T-ML-12/` | `python experiments/paper-ml/T-ML-12/scripts/run_tml12.py --mode full --nproc 3 --region-errors` (≈ 185 CPU-h) | `scripts/analyse_tml12_L.py --mode full --hypotheses` → `raw/L/full-analysis.json`; `paper_gen/gen_tml12.py` | parameters to a given accuracy |
| T-ML-12L | `T-ML-12/` (same run) | — | `scripts/analyse_region12.py raw/L/full.jsonl --json OUT`; `paper_gen/gen_tml12L.py` | error near kinks and peaks |
| T-ML-12c | `T-ML-12c/` | `python experiments/paper-ml/T-ML-12c/time12c.py --modes 1:f64,4:f64,1:f32,4:f32 --reps 30` (plan `plan12c.py`; ≈ 5 h) | `analyse12c.py` → `raw/analyse12c.json`; `paper_gen/gen_tml12c.py` | evaluation cost at equal accuracy |
| T-ML-13 | `T-ML-13/` | `bash experiments/paper-ml/T-ML-13/run_full.sh` (two queues, ≈ 22 h; uses `.venv/bin/python`, override with `PY=...`) | `analyse_t13.py` → `analysis_t13.json`; `make_tables_t13.py` | sequences of tasks without stored data |
| T-ML-11 | `T-ML-11/` | `bash tools/setup_tslib.sh`; `python experiments/paper-ml/T-ML-11/full_tml11.py --tag full --workers 3 --threads 2 --supp` | `analyse_tml11.py --mode full --tag full` (checks completeness first), `stats11.py` | calendar inputs in long-term forecasting (ETTh1/ETTm1) |
| T-ML-3 | `T-ML-3/`, `T-ML-3-rest/` | `python experiments/paper-ml/T-ML-3/tml3_p6.py --mode pilot --ladder 1\|2\|3 --init random-scaled …`; `sh experiments/paper-ml/T-ML-3-rest/run_rest.sh` (uses `.venv/bin/python`, override with `PY=...`) | `analyse_ladder.py raw/p6-pilot-L*-scaled.jsonl` | structure of trained edges (admission of targets) |
| T-ML-10 | `T-ML-10/` | `scripts/run_full.py` | `scripts/analyse_pilot.py` | baselines of the bench (pykan, efficient-kan) |
| thesis figures | `paper_gen/` | — (reads T-ML-12, T-ML-12L, T-ML-12c) | `gen_thesis_figs.py` | parameters and local error figures |
| fig. of the bases | `paper_gen/` | — (deterministic, ≈ 2 s) | `gen_fig_bases.py` | bases of the families |

Exact command lines and arguments of every analysis step: `tools/reproduce_paper.py --list`.

## 3. Experiments E0–E16 used by the paper

These experiments come from the first study of the minimal-spline layer. Each lives in
`experiments/paper-ml/<E>/{scripts,raw,tables,figures}`; shared helpers are in
`experiments/paper-ml/common/`. A script finds its directories relative to its own location, so the
working directory does not matter. **A run overwrites the stored raw files with the same name**: copy
`raw/` first if you want to compare. E5, E5b, E8, E13–E16 were re-run on the current code; their
`raw/PROVENANCE-rerun2-*.json` record the commit and the command.

| Exp. | What it measures | Scripts (`experiments/paper-ml/<E>/scripts/`) | Tables | Time |
|---|---|---|---|---|
| E0 | approximation ceiling without training (direct least squares) | `run_E0.py` | `table-E0-*.tex` | ~20 s |
| E4 | sensitivity to the shape parameter; tolerance window; initialization (E4b) | `run_e4_shape.py`, `run_e4_tolerance.py`, `run_e4_tolerance_lower.py`, `run_e4_two_regimes.py`, `run_e4b_init.py`; tables `make_tables_figures.py` | `table-e4-*.tex` | ~4–6 min per script |
| E5 | multivariate targets: additive, separable, compositional | `run_e5_multidim.py`; tables `make_tables_figures_e56.py` | `table-E5-*.tex` | — |
| E5b | depth as a factor; identity not in the T/H spaces | `E5b/scripts/run_e5b_depth.py`, `run_e5b_identity.py`; tables from `E5/scripts/make_tables_figures_e56.py` | in `E5/tables/`, `E5/figures/` | identity ~3 s |
| E8 | shape parameter from data: two-stage estimate, trainable parameter, failure modes | `run_e8_shape.py`, `run_e810_fixups.py`; tables `make_tables_figures_e810.py` | `table-e8-*.tex` | — |
| E12 | different generating functions on the edges of one layer | `run_e12_hetero.py`, `run_e12_revision.py`, `run_e12_scan_all_n.py` | `table-e12-*.tex` | — |
| E13 | direct least squares versus gradient training (one layer) | `run_e13_direct.py`, `run_e13_matched.py` | `table-e13-direct.tex` | ~40 + 6 min |
| E14 | wall-clock training time (machine-dependent) | `run_e14_timing.py` | `table-e14-timing.tex` | ~4 min |
| E15 | conditioning versus the dimensionless shape scale; working ranges | `run_e15_stability.py`, `run_e15_scale.py` (write their tables) | `table-e15-*.tex` | ~3 + 2 min |
| E16 | structural classes of targets; two layers on more seeds | `run_e16_structure.py`, `run_e16_l2_seeds.py`; tables `make_tables_e16.py` | `table-e16-*.tex` | — |

Run with `python -u experiments/paper-ml/<E>/scripts/<script>.py`. Order: `run_e810_fixups.py` after
`run_e8_shape.py`; `run_e12_revision.py` after `run_e12_hetero.py`.

## 4. Comparing a rerun with the stored results

* **Quantities at the level of rounding** (exact-representation errors, partition-of-unity residuals,
  errors ≈ 1e-16…1e-12 in E0, E13, E15): compare by order of magnitude; the last digits depend on
  BLAS/LAPACK and on the CPU.
* **Condition numbers and least-squares errors above rounding**: several significant digits.
* **Errors after gradient training**: within the spread over seeds (tables report medians over seeds,
  the JSON keeps per-seed values).
* **Timings** (T-ML-12c, E14): machine-dependent; compare ratios between bases, not absolute times.
  Timing runs need a machine without other heavy load.

## 5. Sources of nondeterminism

* **Seeds.** The scripts of `experiments/paper-ml` set seeds locally: model initialisation through
  `model.reset_parameters(torch.Generator().manual_seed(seed))` (`common/gk_harness.py`) or an explicit
  `torch.Generator().manual_seed(...)`, datasets through a dedicated generator common to all bases.
  They do **not** call `minimal_kan.core.training.set_determinism` (only the archived E1/E2 scripts did),
  so `torch.use_deterministic_algorithms` is not switched on (the reruns of `tools/reproduce_paper.py`
  rerun analyses, not training). Seeds are listed in each script.
* **Threads.** For bitwise-stable numbers across machines run with `OMP_NUM_THREADS=1` (and
  `MKL_NUM_THREADS=1` on MKL builds). The thread settings of every full run are in its provenance
  record.
* **Platform.** `sin`, `cos`, `sinh`, `cosh`, `exp` and BLAS reductions may differ in the last bit
  between CPU architectures; this affects only quantities at the level of rounding.

## 6. Provenance

Every full run carries a record written at launch by
`python tools/write_provenance.py --run-dir <dir> --cmd "<command>"`: commit, branch, dirty flag,
`git status`, sha256 of untracked code, package versions, platform, thread variables, and a diff when
the tree was dirty. The records keep the paths of the time of the run; translate old paths with
[`experiments/PATHS-MOVED.md`](../experiments/PATHS-MOVED.md). The records are history and are not
rewritten; `tests/experiments/test_provenance_paths.py` checks that every path they name still resolves
(directly, through the table, or through its short list of individually moved files).

**Re-checking a record (example: T-ML-12).** The records name the commit of the run (`commit`), whether
tracked files were modified (`dirty_tracked`), the diff of those modifications (`diff_file`, stored next
to the record) and sha256 of untracked scripts (`untracked_code_sha256`). To recheck:

1. `git worktree add /tmp/tml12 <commit from the record>` (the commits of the T-ML-12 records,
   e.g. `5f5b89b` for `PROVENANCE-full-analysis.json`, are in the history of `main`);
2. if `dirty_tracked` is true, `git -C /tmp/tml12 apply <record dir>/<diff_file>`;
3. the untracked launch scripts were committed later with the run in `c3274e8`; their sha256 match the
   record for `git show c3274e8:<old path>`. Commit `e9db820` (restructure) changed in these scripts only
   the paths (`experiments/grant_kan` -> `experiments/paper-ml`, no `PYTHONPATH=src`), so the current
   files have other sha256 but the same commands;
4. run the command of the record with the old paths (`experiments/grant_kan/...`) inside the worktree.

## 7. Composition of the comparisons (limitation)

The main parameter and cost comparison (T-ML-12, T-ML-12L, T-ML-12c) compares minimal-spline edges with
the bases of the bench implemented in this repository (`bench/grant_bench`: the polynomial-generator
minimal spline `B`, i.e. quadratic B-splines, cubic B-splines, Chebyshev, Fourier, periodic Fourier,
Gaussian RBF). It contains no MLP, no library KAN
(efficient-kan, FastKAN) and no control with the same basis inside MLP activations. An MLP rival appears
only in T-ML-13, in the "naive" variant without hyperparameter tuning; pykan and efficient-kan are
compared only on the bench of T-ML-10. New protocols should add a tuned MLP, a library KAN at a fixed
version and the same-basis-in-MLP control.

## 8. Raw data and checksums

The raw results of the published runs (`experiments/**/raw/`, about 85 MB) are kept in git so that the
analyses rerun from the repository alone; the history is not rewritten. Their sha256 and those of the
ETT csv files are listed in [`experiments/DATA-MANIFEST.sha256`](../experiments/DATA-MANIFEST.sha256)
(`python tools/data_manifest.py --check` verifies them, `--write` regenerates the list).
Raw data of future runs should be published outside git (Zenodo or similar) with their checksums in
the manifest.
