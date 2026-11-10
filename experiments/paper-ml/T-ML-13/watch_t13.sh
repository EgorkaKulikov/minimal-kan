#!/bin/bash
# T-ML-13 watcher: waits for "DONE FULL" in raw/full_master.log, then runs the frozen analysis
# (analyse_t13.py) and the tables/figure (make_tables_t13.py). Results are marked
# "implementer, not validated". It does not launch or modify any run.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
PY="${PY:-$ROOT/.venv/bin/python}"   # override: PY=/path/to/python
# copy of the analysis report and tables for the manuscript: RESULTS_DIR (default: raw/results of this dir)
RES="${RESULTS_DIR:-$(pwd)/raw/results}"
echo "WATCH START $(date)"
until grep -q "DONE FULL" raw/full_master.log 2>/dev/null; do sleep 120; done
echo "DONE FULL seen $(date)"
$PY analyse_t13.py --raw raw --tag full --out raw/analysis_t13.json --md "$RES/T-ML-13.md" || { echo "ANALYSIS FAILED $(date)"; exit 1; }
$PY make_tables_t13.py --json raw/analysis_t13.json --outdir tables || { echo "TABLES FAILED $(date)"; exit 1; }
mkdir -p "$RES/T-ML-13-tables" && cp tables/* "$RES/T-ML-13-tables/"
echo "ANALYSIS DONE $(date)"
