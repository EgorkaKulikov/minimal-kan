# Reproducing the results

The results of an experiment are `experiments/<name>/results/analysis.json` and `results/tables/`. They are
computed from the stored records in `results/raw/`, which are kept in git. Three levels of reproduction are
available, from seconds to hours.

## Current standalone ML paper: start here

[reproduce-paper-ml.md](reproduce-paper-ml.md) maps the current four tables and two
figures to the retained records, including the validation-selected n20 scan, the
80 validation-selected networks and the subsequent uniform descriptive analysis.
After installing the source/analysis environment:

```bash
python -B tools/reproduce_paper_ml.py --out ../paper-ml-output
```

The command writes JSON/CSV/TeX tables, PDF/PNG figures, numerical verification
reports and hashes into a **new external** directory. It replays saved predictions
and reanalyses saved errors; it does not fit, train or measure time. No private
manuscript repository, TeX, forecasting setup, ETT data or network is required.
The saved-data analysis uses a portable subprocess controller with a 120-second deadline.
The full route has been checked on macOS; Windows execution has not been runtime-tested.
Optional fresh fitting and training retain their separately documented POSIX requirements.

The older `mkbench verify --all` route below intentionally retains historical
protocols and tables. It does **not** substitute the new validation-selected
Table 3 or the uniform-rule Table 2 for their historical counterparts. Nor does
reproducing the stored timing ratio verify the approximation error of the exact
timed feature configurations: see the current-paper guide's cost-proxy discussion.

## 1. Analysis of the stored records (any platform, seconds)

```bash
pip install -e ".[dev,bench]" && pip install -e bench
mkbench verify --all                       # every experiment: numbers rtol 1e-12, atol 1e-14, verdicts exact
mkbench verify lsq-accuracy-ceiling        # one experiment, also by alias: mkbench verify E0
```

`verify` re-runs the analysis on `results/raw/` and compares it with `results/analysis.json`. This is what
CI runs on every push. It checks the analysis code only: the library and the training code are not re-run
by `verify`. In CI they are exercised by the smoke test `tests/bench_pkg/test_review_v2_ci_smoke_suites.py`
(one small job per suite: a record is written, its numbers are finite, a rerun gives the same numbers; no
comparison with the stored numbers) and by the property tests of the library; a comparison of re-trained
cells with the stored runs is level 2 below (reference platform). The rendered tables are skipped by `--all`: they print rounding-level numbers to the
last digit, which may differ between BLAS / libm builds.

## 2. Re-computation of a sample (reference platform, minutes)

```bash
mkbench resample param-efficiency --cells 8 --seeds 1     # re-run a sample of stored jobs, compare metrics
pytest -q                                                 # includes the tests marked reference_platform
```

`resample` recomputes stored jobs with the current code and compares the metrics with the stored records.
Least-squares and closed-form results agree to rounding; trained models agree bit for bit only on the
platform that produced them, because training trajectories amplify last-bit differences. The tests marked
`reference_platform` (byte-identical tables, quick resamples, golden fixtures of the library) therefore hold
only there and are skipped by CI.

How each experiment was checked against the implementation that produced its stored records, including
the cells where a recomputation differs and why, is recorded in `experiments/<name>/MIGRATION.md`.

## 3. Full runs (hours)

```bash
mkbench run <name> --workers 8
mkbench analyse <name>
```

`run` resumes: a job is skipped when a record with the same `cell#seed#job_hash` exists (`job_hash` covers
the method, target, factors, task parameters, data seed, budget, stop rule and metrics, so an edited
`config.yaml` re-runs the jobs it changes); stored records without `job_hash` are matched by `cell#seed`. Every launch writes `results/raw/PROVENANCE-*.json`
(commit, dirty flag and diff, package versions, command, config). The forecasting experiment
(`forecasting-calendar-edges`) additionally needs Time-Series-Library and TimeKAN at pinned commits with
patches and the ETT data: [installation.md](installation.md).

## Reference environment

The stored records were produced on macOS (Apple silicon, 8 cores), CPU only, Python 3.12.4, torch 2.13.0,
numpy 2.5.2, scipy 1.18.1, all computations in `float64`. The exact environment is
`requirements-paper.lock.txt`:

```bash
pip install -r requirements-paper.lock.txt
pip install --no-deps -e . && pip install --no-deps -e bench
```

## Integrity of the stored data

`experiments/DATA-MANIFEST.sha256` lists the sha256 of every stored record and of the ETT data files
(`sha256sum`-compatible):

```bash
python tools/data_manifest.py --check            # every listed file: present and with the listed hash
python tools/data_manifest.py --check --strict   # also fail on raw files that are not listed
python tools/data_manifest.py --check --only a.jsonl b.json   # only these basenames
python tools/data_manifest.py --write            # regenerate after a new run
```

`--check` exits with code 1 on a hash mismatch, on a missing tracked file (`MISSING`) and when `--only`
matches nothing; a listed third-party file that is absent (the ETT data in `third_party/`) is reported as
`absent` and is not an error.  A raw file that is not in the manifest gives `warning: unlisted`; with
`--strict` it is an error.

The three current-paper addenda are not located under legacy `results/raw/`
paths. The legacy manifest therefore does not enumerate their NPZ, PT and
history files. Their package-local `ARTIFACTS.sha256`, export manifests and
source fingerprints are checked by the current-paper replay commands; the
renderer also hashes its complete output. Do not treat the legacy manifest
alone as verification of those addenda.

`mkbench verify` (sections 1 and 2) compares timing results within a factor: `--timing-ratio R` (default 3)
sets the factor, `--no-check-timing` skips them.
