#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
PY=${PY:-python}
D=experiments/grant_kan/scouts/AB
for t in A1 A3 A2 A5; do $PY $D/runA.py $t 0.01; done > $D/raw/runA_noise.log 2>&1
echo "RUNA NOISE DONE" >> $D/raw/runA_noise.log
