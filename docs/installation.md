# Installation

## Base environment

Python 3.12 (tested with 3.12.4) on CPU.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .                 # library only: torch, numpy, scipy, mpmath
.venv/bin/pip install -e ".[dev,bench]"    # + pytest/ruff and the bench of the ML paper
.venv/bin/python -m pytest -q              # test suite
.venv/bin/python examples/quickstart.py
```

`pip install -e .` installs the package `minimal_kan` (subpackages `core`, `bench`, `kan2`) from
`src/`; scripts and tests import it as `minimal_kan.<subpackage>.<module>`. Nothing has to be added
to `PYTHONPATH`.

Extras:

* `dev` — pytest and ruff.
* `bench` — dependencies of `minimal_kan.bench`, the test bench of the ML paper (baselines pykan and
  efficient-kan, grant_bench). `minimal_kan.bench` is shipped with the package because the
  experiments import it, but it is not public API.
* `paper` — everything the scripts under `experiments/` and `tools/` need (currently = `bench`).
* `tslib` — the forecasting experiment T-ML-11 only (see below).

The base dependencies are lower bounds. To recreate the exact environment of the published runs use
the lock file:

```bash
.venv/bin/pip install -r requirements-paper.lock.txt
.venv/bin/pip install --no-deps -e .
```

Reference environment: macOS on Apple silicon, 8 cores, Python 3.12.4, torch 2.13.0, numpy 2.5.2,
scipy 1.18.1, mpmath 1.3.0, sympy 1.14.0, matplotlib 3.11.1, pandas 2.3.3, scikit-learn 1.7.2
(the full list is `requirements-paper.lock.txt`). No GPU is used; all computations are in `float64`.

## Forecasting experiment (Time-Series-Library, TimeKAN)

Only the forecasting experiment T-ML-11 of the ML paper needs third-party code:

```bash
.venv/bin/pip install -e ".[bench,tslib]"   # = requirements-tslib.txt
bash tools/setup_tslib.sh             # third_party/: TSLib @ 4e938a1, TimeKAN @ 3a7c366 + patches
# offline or from a mirror:
TSLIB_URL=/path/to/clone TIMEKAN_URL=/path/to/clone bash tools/setup_tslib.sh
```

* The extra `tslib` pins pandas and scikit-learn to the versions of the venv of the forecasting run
  (pandas 2.3.3, scikit-learn 1.7.2); they are the versions of `requirements-paper.lock.txt` as well.
* `tools/setup_tslib.sh` clones both projects into `third_party/` (ignored by git), checks out the
  pinned commits and applies `experiments/paper-ml/T-ML-11/patches/` (seed rule, the calendar KAN model,
  progress logging; for TimeKAN the same seed rule and the last incomplete test batch kept). It is
  idempotent. What every patch does: [`experiments/paper-ml/T-ML-11/patches/README.md`](../experiments/paper-ml/T-ML-11/patches/README.md).
* The datasets are not downloaded: put `ETTh1.csv` and `ETTm1.csv` into
  `third_party/Time-Series-Library/dataset/ETT-small/`.
* The calendar KAN model inside TSLib loads `src/minimal_kan/bench/calendar_kan.py`; the experiment
  driver passes that directory in the environment variable `MINIMAL_KAN_SRC`.
