#!/bin/sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="${REPO:-$(git rev-parse --show-toplevel)}/src"
PY=${PY:-python}
for T in T1 T2 T3; do for W in 3.827 8.526 15.4; do $PY runL2.py $T $W; done; done
$PY runL2.py A2 0
for T in T4 T5; do for W in 3.827 8.526 15.4; do $PY runL2.py $T $W; done; done
echo "DONE ALL"
