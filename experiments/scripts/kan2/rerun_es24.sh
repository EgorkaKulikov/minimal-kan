#!/usr/bin/env bash
# ES2/ES4 rerun after A-21 (theta search) and A-22 (STLSQ threshold): 15 parts, P in parallel.
# usage: bash experiments/scripts/kan2/rerun_es24.sh [PART ...]   (default: ALL)
# PART: es2-<FAM>-t<i>a (K=50,200) | es2-<FAM>-t<i>b (K=1000) | es2-TE-t<i> (all K) | es4-<prob>
# env: P (parallel, 4), NT (threads per part, 2), TMAX (s per part, 1800), PY (interpreter)
# logs: raw/logs/rerun-<PART>.log; per-part lines and "RERUN DONE rc=" in raw/logs/rerun-all.log
set -u
shopt -s nullglob
S="$(cd "$(dirname "$0")" && pwd)"
RAW="$(cd "$S/../../raw/kan2" && pwd)"
LOG="$RAW/logs"
PY="${PY:-python3}"
P="${P:-4}"; NT="${NT:-2}"; TMAX="${TMAX:-1800}"
# thread count: BLAS via env, torch via TORCH_NUM_THREADS (es24_common); stamp field "threads"
export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT VECLIB_MAXIMUM_THREADS=$NT \
       OPENBLAS_NUM_THREADS=$NT TORCH_NUM_THREADS=$NT S LOG PY TMAX
ALL="es2-TE-t0 es2-TE-t1 es2-ET-t0b es2-ET-t1b es2-ET-t2b es2-EP-t0b es2-EP-t1b
     es2-ET-t0a es2-ET-t1a es2-ET-t2a es2-EP-t0a es2-EP-t1a es4-f2 es4-ET es4-f1"

cmd() {  # PART -> python arguments
  local f=${1#*-}; f=${f%%-*}; local t=${1##*-}
  case $1 in
    es2-*-t[0-9]a) echo "run_es2.py --fam $f --th ${t:1:1} --K 50,200 --part $t" ;;
    es2-*-t[0-9]b) echo "run_es2.py --fam $f --th ${t:1:1} --K 1000 --part $t" ;;
    es2-*-t[0-9])  echo "run_es2.py --fam $f --th ${t:1:1} --part $t" ;;
    es4-*)         echo "run_es4.py --prob $t" ;;
    *) return 1 ;;
  esac
}

one() {  # run one part with time limit TMAX, log to raw/logs/rerun-<PART>.log
  local c rc t0=$SECONDS
  c=$(cmd "$1") || { echo "PART $1 rc=2 unknown part" >> "$LOG/rerun-all.log"; return 2; }
  ( cd "$S" && echo "== $(date -u +%FT%TZ) $1: $c NT=$OMP_NUM_THREADS" &&
    perl -e 'alarm shift; exec @ARGV' "$TMAX" "$PY" $c ) > "$LOG/rerun-$1.log" 2>&1
  rc=$?
  echo "PART $1 rc=$rc t=$((SECONDS - t0))s :: $(tail -1 "$LOG/rerun-$1.log")" >> "$LOG/rerun-all.log"
  return $rc
}
export -f cmd one

mkdir -p "$LOG"
PARTS=${*:-$ALL}
echo "== RERUN START $(date -u +%FT%TZ) P=$P NT=$NT TMAX=$TMAX parts:" $PARTS >> "$LOG/rerun-all.log"
t0=$SECONDS
printf '%s\n' $PARTS | xargs -P "$P" -n 1 bash -c 'one "$0"'
rc=$?
( cd "$S" && "$PY" summarize_es24.py ) > "$RAW/ES24-summary-A22.txt" 2>&1 || rc=$((rc ? rc : 10))
( cd "$S" && "$PY" check_es24_integrity.py "$RAW"/ES2-*.json "$RAW"/ES4-*.json ) \
  > "$RAW/ES24-integrity-A22.txt" 2>&1 || rc=$((rc ? rc : 11))
grep -qi mismatch "$RAW/ES24-integrity-A22.txt" && rc=$((rc ? rc : 12))
echo "RERUN DONE rc=$rc wall=$((SECONDS - t0))s $(date -u +%FT%TZ)" >> "$LOG/rerun-all.log"
exit $rc
