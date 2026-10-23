#!/bin/bash
# T-ML-13 full run (protocol p3 + pilot amendment 2026-10-22): 19 cells, main seeds 1-10,
# space/B/lambda selection on seeds 1-3, buffer 10 (1-D, descriptive), rule-12 doubling (hypothesis cells).
# Two queues (<= 2 processes), OMP/MKL = 1. Resumable: a cell whose phase output exists is skipped
# (phase A: state file has "spaces"; phase B: state has "t_main"; phase D: state has "t_double").
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=/Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/t13/src
PY=/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python
TAG=full
has() { $PY -c "import json,sys;s=json.load(open('raw/${TAG}_$1_state.json'));sys.exit(0 if '$2' in s else 1)" 2>/dev/null; }
cell() {
  c=$1
  if ! has $c spaces; then rm -f raw/${TAG}_${c}.jsonl; $PY t13run.py A $c --tag $TAG || return 1; fi
  if ! has $c t_main; then $PY t13run.py B $c --tag $TAG --seeds 1,2,3,4,5,6,7,8,9,10 || return 1; fi
  if ! has $c t_double; then $PY t13run.py D $c --tag $TAG || return 1; fi
  echo "CELL DONE $c $(date)"
}
# balanced by pilot timings: [2,5,1] ~2.5 CPU-h, [2,1] ~1.0, [edge] ~0.8
Q1="a1-251 a3-251 s_mid-edge s_high-edge d_mid-edge a2-21 a3-21 R-edge a1-21-one a3-21-one"
Q2="a2-251 a4-251 a1-21 s_low-edge d_low-edge d_high-edge k-edge a4-21 a2-21-one"
echo "START $(date)"
( for c in $Q1; do cell $c; done; echo "DONE Q1 $(date)" ) > raw/full_q1.log 2>&1 &
( for c in $Q2; do cell $c; done; echo "DONE Q2 $(date)" ) > raw/full_q2.log 2>&1 &
wait
echo "DONE FULL $(date)"
