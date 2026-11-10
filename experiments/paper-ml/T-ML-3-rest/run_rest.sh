#!/bin/sh
# T-ML-3: declared ladder L2 on the three targets outside the pilot (rule-conflicts 2026-10-22, option (ii)).
# Byte-identical copy of T-ML-3/tml3_p6.py (code of commit d1f74ea used for the pilot L2), own raw/ dir.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
PY="${PY:-$ROOT/.venv/bin/python}"   # override: PY=/path/to/python
T=sep2d_harm,sep2d_exp,comp2d_exp
cd "$(dirname "$0")"
$PY -W ignore tml3_p6.py --mode floor --targets $T --init random-scaled > raw/floor.log 2>&1
$PY -W ignore tml3_p6.py --mode pilot --ladder 2 --init random-scaled --targets $T --nproc 2 > raw/p6-pilot-L2-scaled.log 2>&1
echo "DONE REST" >> raw/p6-pilot-L2-scaled.log
