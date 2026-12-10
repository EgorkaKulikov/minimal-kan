# Installation

## Mini-KAN v23 reproduction

Start with the [Mini-KAN v23 reproduction guide](reproduce-mskan.md). The table
exporter needs Python 3.12 and a source checkout, but no Mini-KAN installation.
The guide lists the additional dependencies for reconstructing the error maps
and links to separate instructions for rerunning experiments.

## Base environment

Python 3.12 (tested with 3.12.4) on CPU.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .                 # library only: torch, numpy, mpmath
.venv/bin/pip install -e ".[dev,bench]"    # + pytest, ruff, external baselines and analysis packages
.venv/bin/pip install -e bench             # experiment base minimal_kan_bench (command mkbench)
.venv/bin/python -m pytest -q -m "not slow and not reference_platform"
.venv/bin/python examples/quickstart.py
```

`pip install -e .` installs the package `minimal_kan` (subpackages `basis`, `nn`, `fit`, `baselines`) from
`src/`; `pip install -e bench` installs `minimal_kan_bench` from `bench/src/`. Nothing has to be added to
`PYTHONPATH`.

Extras of `minimal-kan`:

* `dev` — pytest and ruff.
* `bench` — the external baselines pykan and efficient-kan (wrapped by `minimal_kan.baselines`) and the
  packages used by the experiment base and the analyses (matplotlib, pandas, scikit-learn, sympy, tqdm,
  PyYAML).
* `paper` — everything the experiments and tools need (currently = `bench`).
* `tslib` — the forecasting experiment only (see below).

The base dependencies are lower bounds. The exact environment of the stored runs is the lock file:

```bash
.venv/bin/pip install -r requirements-paper.lock.txt
.venv/bin/pip install --no-deps -e . && .venv/bin/pip install --no-deps -e bench
```

Reference environment: macOS on Apple silicon, 8 cores, Python 3.12.4, torch 2.13.0, numpy 2.5.2,
scipy 1.18.1, mpmath 1.3.0, sympy 1.14.0, matplotlib 3.11.1, pandas 2.3.3, scikit-learn 1.7.2 (the full list
is `requirements-paper.lock.txt`). No GPU is used; all computations are in `float64`.

## Forecasting experiment (Time-Series-Library, TimeKAN)

Only new or resampled runs of `experiments/forecasting-calendar-edges` need the external
forecasting code and ETT data. Its saved-record analysis works without either.

```bash
.venv/bin/pip install -e ".[bench,tslib]"   # = requirements-tslib.txt
bash tools/setup_tslib.sh             # third_party/: TSLib @ 4e938a1, TimeKAN @ 3a7c366 + patches
# offline or from a mirror:
TSLIB_URL=/path/to/clone TIMEKAN_URL=/path/to/clone bash tools/setup_tslib.sh
```

* The extra `tslib` pins pandas and scikit-learn to the versions of the forecasting runs (pandas 2.3.3,
  scikit-learn 1.7.2), which are also those of `requirements-paper.lock.txt`.
* `tools/setup_tslib.sh` clones both projects into `third_party/` (ignored by git), checks out the pinned
  commits and applies `experiments/forecasting-calendar-edges/patches/` (seed rule, progress logging; for
  TimeKAN the same seed rule and the last incomplete test batch kept). It is idempotent. What every patch
  does: [`patches/README.md`](../experiments/forecasting-calendar-edges/patches/README.md).
* The datasets are not downloaded: put `ETTh1.csv` and `ETTm1.csv` into
  `third_party/Time-Series-Library/dataset/ETT-small/`; `tools/data_manifest.py --check` verifies their
  sha256.
* The calendar-edge model runs inside TSLib from a scratch copy of the checkout whose `models/CalendarKAN.py`
  is the bench model on `minimal_kan.nn` (`bench/src/minimal_kan_bench/suites/forecasting_e/`).
