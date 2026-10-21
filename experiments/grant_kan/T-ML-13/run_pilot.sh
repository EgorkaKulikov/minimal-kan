#!/bin/bash
# T-ML-13 pilot (protocol p3, P-4): 3 cells, selection seeds 1-3, main seeds 1-2, <= 2 processes.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=/Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/t13/src
PY=/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python
echo "START $(date)"
( $PY t13run.py A s_mid-edge --tag pilot && $PY t13run.py A a1-21 --tag pilot ) > raw/pilot_q1.log 2>&1 &
( $PY t13run.py A a1-251 --tag pilot ) > raw/pilot_q2.log 2>&1 &
wait
echo "PHASE A DONE $(date)"
$PY t13run.py lr --tag pilot
( $PY t13run.py B a1-251 --tag pilot --seeds 1,2 ) >> raw/pilot_q2.log 2>&1 &
( $PY t13run.py B s_mid-edge --tag pilot --seeds 1,2 && $PY t13run.py B a1-21 --tag pilot --seeds 1,2 ) >> raw/pilot_q1.log 2>&1 &
wait
echo "PHASE B DONE $(date)"
$PY pilot_gates.py pilot
echo "DONE PILOT $(date)"
