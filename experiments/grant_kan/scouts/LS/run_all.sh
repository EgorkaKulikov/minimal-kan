#!/bin/sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="${REPO:-$(git rev-parse --show-toplevel)}/src"
PY=${PY:-python}
cd "$(dirname "$0")"
$PY run_stable.py L
$PY run_stable.py L2
echo "DONE ALL"
