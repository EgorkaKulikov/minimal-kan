#!/usr/bin/env bash
# ES5 mode (a) batch (plan experiment-plan-ES5*.md §5, §8; A-24: P4 only omega=8).
# usage: bash experiments/scripts/kan2/rerun_es5.sh          # main: x1 parts
#        bash experiments/scripts/kan2/rerun_es5.sh double   # x2 budget (ml-rule 16)
#        bash experiments/scripts/kan2/rerun_es5.sh PART ... # selected parts
# PART: <prob>_<cfg>_<variant>[_s<a>-<b>][_x2]; variant spec|B|cub|mlp (10 seeds) | det
#       (spec-i, B-i trained from S6-a + A1 LSQ). Mode (b) (residual loss) is NOT included.
# env: P (parallel, 4), NT (threads per part, 2), TMAX (s per part, 480), PY (interpreter)
# logs: raw/logs/es5-<PART>.log; per-part lines and "RERUN DONE rc=" in raw/logs/es5-all.log
set -u
S="$(cd "$(dirname "$0")" && pwd)"
RAW="$(cd "$S/../../raw/kan2" && pwd)"
LOG="$RAW/logs"
PY="${PY:-python3}"
P="${P:-4}"; NT="${NT:-2}"; TMAX="${TMAX:-480}"
export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT VECLIB_MAXIMUM_THREADS=$NT \
       OPENBLAS_NUM_THREADS=$NT TORCH_NUM_THREADS=$NT S LOG PY TMAX

# split by seeds (_s0-4, _s5-9) only parts estimated >240 s: none by ES5-smoke (max run
# 9.6 s at NT=2, P4 spec; 10 seeds <= ~100 s)
CFGS="P1_1 P1_2 P1_3 P2_1 P2_2 P2_4 P3_0.1 P3_0.05 P3_0.02 P4_8"
main_parts() {
  local c v
  for c in $CFGS; do
    for v in spec B cub mlp det; do echo "${c}_$v"; done
  done
}
double_parts() {  # ml-rule 16: budget x2 (6000 Adam + 50 LBFGS calls), A3-spec and A3-B
  local c v
  for c in P1_1 P2_1; do for v in spec B cub mlp; do echo "${c}_${v}_x2"; done; done  # A-25: all trained competitors
}

cmd() {  # PART -> python arguments
  local IFS=_ a s="0-9" m=1 x
  read -r -a a <<< "$1"
  [ ${#a[@]} -ge 3 ] || return 1
  for x in "${a[@]:3}"; do
    case $x in s*) s=${x#s} ;; x2) m=2 ;; *) return 1 ;; esac
  done
  echo "run_es5.py --prob ${a[0]} --cfg ${a[1]} --variant ${a[2]} --seeds $s --budget-mult $m"
}

one() {  # run one part with time limit TMAX, log to raw/logs/es5-<PART>.log
  local c rc t0=$SECONDS
  c=$(cmd "$1") || { echo "PART $1 rc=2 unknown part" >> "$LOG/es5-all.log"; return 2; }
  ( cd "$S" && echo "== $(date -u +%FT%TZ) $1: $c NT=$OMP_NUM_THREADS" &&
    perl -e 'alarm shift; exec @ARGV' "$TMAX" "$PY" $c ) > "$LOG/es5-$1.log" 2>&1
  rc=$?
  echo "PART $1 rc=$rc t=$((SECONDS - t0))s :: $(tail -1 "$LOG/es5-$1.log")" >> "$LOG/es5-all.log"
  return $rc
}
export -f cmd one

mkdir -p "$LOG"
case "${1:-}" in
  "") PARTS=$(main_parts) ;;
  double) PARTS=$(double_parts) ;;
  *) PARTS="$*" ;;
esac
n=$(printf '%s\n' $PARTS | wc -l | tr -d ' ')
echo "== RERUN START $(date -u +%FT%TZ) P=$P NT=$NT TMAX=$TMAX n=$n parts:" $PARTS >> "$LOG/es5-all.log"
t0=$SECONDS
printf '%s\n' $PARTS | xargs -P "$P" -n 1 bash -c 'one "$0"'
rc=$?
echo "RERUN DONE rc=$rc n=$n wall=$((SECONDS - t0))s $(date -u +%FT%TZ)" >> "$LOG/es5-all.log"
exit $rc
