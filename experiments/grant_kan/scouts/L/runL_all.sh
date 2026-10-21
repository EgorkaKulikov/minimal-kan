#!/bin/sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="${REPO:-$(git rev-parse --show-toplevel)}/src"
PY=${PY:-python}
for T in T1 T2 T3 T4 T5; do for W in 3.827 8.526 15.4; do $PY runL.py $T $W; done; done
$PY runL.py A2 0
echo "DONE ALL"
