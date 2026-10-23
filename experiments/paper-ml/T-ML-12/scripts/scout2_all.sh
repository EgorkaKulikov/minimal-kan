#!/bin/bash
# Scout-2 driver: 3 parallel workers, OMP=1.
cd "$(dirname "$0")/../../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src
PY=../../minimal-kan/.venv/bin/python
cat experiments/grant_kan/T-ML-12/raw/scout2/targets.txt | xargs -P 3 -I{} sh -c "[ -f experiments/grant_kan/T-ML-12/raw/scout2/{}.json ] || $PY experiments/grant_kan/T-ML-12/scripts/scout2_run.py {}"
echo ALL DONE
