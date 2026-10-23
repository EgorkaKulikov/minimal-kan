#!/bin/bash
# T-ML-12 r13: wait for pilot P-12 r13 to finish, then print the declared pilot gates
# (analyse_tml12_L.py --mode pilot-r13, WITHOUT --hypotheses). Does NOT launch the full run;
# launch command: papers/grant-kan/paper-ml/results/T-ML-12-launch.md.
set -u
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
PY=/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python
PILOT_PID=${1:-55812}
cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src
while kill -0 "$PILOT_PID" 2>/dev/null; do sleep 300; done
echo "pilot $PILOT_PID finished at $(date)"
$PY experiments/grant_kan/T-ML-12/scripts/analyse_tml12_L.py --mode pilot-r13 \
    > experiments/grant_kan/T-ML-12/raw/L/pilot-r13-gates.txt 2>&1
echo "GATES PRINTED $(date)" >> experiments/grant_kan/T-ML-12/raw/L/pilot-r13-gates.txt
