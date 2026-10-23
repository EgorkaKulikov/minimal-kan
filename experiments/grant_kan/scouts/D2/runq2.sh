#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH="${REPO:-$(git rev-parse --show-toplevel)}/src"
PY=${PY:-python}
for s in 1 2 3 4 5; do $PY d2blocks.py 2d21 $s; done
$PY d2blocks.py 2d5 3
echo "DONE Q2"
