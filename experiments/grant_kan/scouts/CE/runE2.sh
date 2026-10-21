#!/bin/bash
cd "$(dirname "$0")"
PY=${PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cat jobsE_rest.txt | xargs -P 3 -L 1 sh -c "$PY -W ignore scoutE_train.py \$0 \$1 \$2 \$3 \$4 \$5 \$6 >> raw/scoutE.jsonl 2>>raw/scoutE.err"
echo "SCOUT E DONE" >> raw/scoutE.log
