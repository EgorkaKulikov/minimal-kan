#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
PY=${PY:-python}
D=experiments/grant_kan/scouts/AB
(for t in A1 A3 A5; do $PY $D/runA.py $t; done) > $D/raw/runA_1.log 2>&1 &
(for t in A2 A4 A6; do $PY $D/runA.py $t; done) > $D/raw/runA_2.log 2>&1 &
wait
echo "RUNA ALL DONE" >> $D/raw/runA_1.log
