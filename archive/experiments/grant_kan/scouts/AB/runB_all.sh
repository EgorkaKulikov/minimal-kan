#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
PY=${PY:-python}
D=experiments/grant_kan/scouts/AB
(for t in A1 A4 B7; do $PY $D/runB.py $t; done) > $D/raw/runB_1.log 2>&1 &
(for t in A3 A5 B8; do $PY $D/runB.py $t; done) > $D/raw/runB_2.log 2>&1 &
wait
echo "RUNB ALL DONE" >> $D/raw/runB_1.log
