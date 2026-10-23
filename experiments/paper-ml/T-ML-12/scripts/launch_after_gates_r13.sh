#!/bin/bash
# T-ML-12: after pilot r13 gates are printed, launch the FULL run (with --region-errors)
# ONLY if the mechanical gates hold: no 'Traceback' in gates, no budget forecast > 250 CPU-h line
# flagged by the analysis, no divergence flag. Otherwise write STOP and do nothing.
set -u
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"; cd "$ROOT"
G=experiments/grant_kan/T-ML-12/raw/L/pilot-r13-gates.txt
L=experiments/grant_kan/T-ML-12/raw/L/launch-decision.txt
while ! { [ -f "$G" ] && grep -q "GATES PRINTED" "$G"; }; do sleep 300; done
{
echo "gates seen at $(date)"
if grep -q "Traceback" "$G"; then echo "STOP: analysis error in gates file"; exit 0; fi
if grep -Eiq "budget.*(exceed|> *250|over stop|STOP)" "$G"; then echo "STOP: budget forecast exceeds 250 CPU-h -> declared cut order (-e-p11) needs supervisor"; exit 0; fi
if grep -Eiq "diverg[a-z]* *[:=] *[1-9]" "$G"; then echo "STOP: divergences reported"; exit 0; fi
echo "mechanical gates OK -> launching full run"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src
nohup /Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python \
  experiments/grant_kan/T-ML-12/scripts/run_tml12.py --mode full --nproc 3 --region-errors \
  > experiments/grant_kan/T-ML-12/raw/L/full.log 2>&1 &
echo "full run PID $! started $(date)"
} >> "$L" 2>&1
