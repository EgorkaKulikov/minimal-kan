# Reproducing the results

The results of an experiment are `experiments/<name>/results/analysis.json` and `results/tables/`. They are
computed from the stored records in `results/raw/`, which are kept in git. Three levels of reproduction are
available, from seconds to hours.

## Mini-KAN v23 results

For the tables and figures in Mini-KAN v23, start with the
[reproduction guide](reproduce-mskan.md). It maps each reported result to its
command and output file and links to the instructions for rerunning experiments.
The `mkbench` commands below reproduce the individual experiment records, not
the manuscript's tables and figures as assembled for v23.

## 1. Analysis of the stored records (any platform, seconds)

```bash
pip install -e ".[bench]"
python bench/mkbench.py verify --all                       # every experiment: numbers rtol 1e-12, atol 1e-14, verdicts exact
python bench/mkbench.py verify lsq-accuracy-ceiling        # one experiment, also by alias: python bench/mkbench.py verify E0
```

`verify` re-runs the analysis on `results/raw/` and compares it with `results/analysis.json`. This is what
CI runs on every push. It checks the analysis code only: the library and the training code are not re-run
by `verify`. In CI they are exercised by the smoke test `bench/tests/test_review_v2_ci_smoke_suites.py`
(one small job per suite: a record is written, its numbers are finite, a rerun gives the same numbers; no
comparison with the stored numbers) and by the property tests of the library; a comparison of re-trained
cells with the stored runs is level 2 below (reference platform). The rendered tables are skipped by `--all`: they print rounding-level numbers to the
last digit, which may differ between BLAS / libm builds.

## 2. Re-computation of a sample (reference platform, minutes)

```bash
python bench/mkbench.py resample param-efficiency --cells 8 --seeds 1     # re-run a sample of stored jobs, compare metrics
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

For pykan or efficient-kan, follow the [external baseline setup](installation.md#external-baselines).

```bash
python bench/mkbench.py run <name> --workers 8     # use --workers 1 for timing experiments
python bench/mkbench.py analyse <name>
```

`run` resumes only jobs with successful records matching both the configuration and execution
fingerprints. Each launch stage that schedules jobs writes a unique `results/raw/PROVENANCE-*.json`
(commit, dirty flag and diff, package versions, command, config). New journal rows link to their
stamp. See [experiment commands](experiments.md#commands) for how to keep journals and stamps together.
The forecasting experiment
(`forecasting-calendar-edges`) additionally needs Time-Series-Library and TimeKAN at pinned commits with
patches and the ETT data: [installation.md](installation.md).

## Reference environment

The stored records were produced on macOS (Apple silicon, 8 cores), CPU only, Python 3.12.4, torch 2.13.0,
numpy 2.5.2, scipy 1.18.1, all computations in `float64`. The exact environment is
`requirements-paper.lock.txt`:

```bash
pip install -r requirements-paper.lock.txt
pip install --no-deps -e .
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
`absent` and is not an error. Missing ETT reference digests are errors even if the datasets are absent.
`--write` retains the published ETT digests and updates only the raw-result entries. A raw file that is
not in the manifest gives `warning: unlisted`; with `--strict` it is an error.

The experiment addenda are not stored under `results/raw/`, so the data
manifest does not enumerate their NPZ, PT and history files. The individual
verification commands use package-local `ARTIFACTS.sha256`, export manifests
and source fingerprints. The repository-wide data manifest alone does not
verify those addenda.

`python bench/mkbench.py verify` (sections 1 and 2) compares timing results within a factor: `--timing-ratio R` (default 3)
sets the factor, `--no-check-timing` skips them.
