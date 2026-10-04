#!/usr/bin/env bash
# EX batch (plan experiment-plan-EX*.md, draft; A-39, A-41): parts <=7 min (alarm TMAX=420 s), P<=4; bash 3.2 compatible.
# groups: ex1 (RBF-w LSQ, 1 part) | ex2 (EC5: LSQ + [1,1] training, 3 parts) | ex2t (timing: forced P=1, NT=1,
#         must run alone, refuses if other experiment python processes run; ps snapshots before/after) |
#         ex3 (EC3y: unchanged run_ec3.py --save-edges, sepE/comp x [2,2,1],[2,4,1] x spec, spec+-0.05, B, seeds 1-10
#         -> raw/EC3x-EX3_<tg>_<arch>_<var>.{json,npz}; EC3-*.json untouched; resume per seed, rerun until all rc=0)
# usage: bash rerun_ex.sh GROUP|PART ...   (no default; order ex1 -> ex2 -> ex3, ex2t alone; A-44 (d))
#        bash rerun_ex.sh --list [GROUP|PART ...]   # dry run: part -> command
# env: P (4), NT (threads per part, 2), TMAX (420), PY; logs raw/logs/ex-<PART>.log, summary + "RERUN DONE rc=" in raw/logs/ex-all.log
set -u
S="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$S/../../.." && pwd)"; LOG="$S/../../raw/kan2/logs"
R=experiments/raw/kan2                            # relative to ROOT (no spaces in arguments)
PY="${PY:-python3}"; TMAX="${TMAX:-420}"
ex1_parts() { echo EX1_all; }
ex2_parts() { echo EX2_lsq EX2_train_s1-4 EX2_train_s5-7 EX2_train_s8-10; }  # A-45 m2: <=7 min each
ex2t_parts() { echo EX2t_ET15; }
ex3_parts() { for tg in sepE comp; do for ar in 221 241; do for v in spec spec+0.05 spec-0.05 B; do
  echo "EX3_${tg}_${ar}_${v}"; done; done; done; }
cmd() {
  case "$1" in
    EX1_all) echo "run_ex1.py --part EX1_all --out $R/EX1-all.json" ;;
    EX2_lsq) echo "run_ex2.py --part EX2_lsq --lsq --out $R/EX2-lsq.json" ;;
    EX2_train_s*) echo "run_ex2.py --part $1 --train --seeds ${1#EX2_train_s} --out $R/EX2-$1.json" ;;
    EX2t_ET15) echo "ex2_timing.py --part EX2t_ET15 --out $R/EX2-timing.json" ;;
    EX3_*) local r=${1#EX3_}; local tg=${r%%_*}; r=${r#*_}; local ar=${r%%_*}; local v=${r#*_}
      echo "run_ec3.py --part $1 --targets $tg --archs $ar --vars $v --seeds 1-10 --save-edges --out $R/EC3x-$1.json" ;;
    *) return 1 ;;
  esac
}
expand() { for a in "$@"; do case "$a" in ex1|ex2|ex2t|ex3) ${a}_parts ;; *) echo "$a" ;; esac; done; }
if [ "${1:-}" = "--list" ]; then
  shift; G="$*"; [ -z "$G" ] && G="ex1 ex2 ex2t ex3"; n=0
  for p in $(expand $G); do c=$(cmd "$p") || c=NONE; f=${c%% *}; n=$((n+1))
    [ "$c" = NONE ] || [ -f "$S/$f" ] || c="$c  [script pending]"; echo "$p -> $c"; done
  echo "parts: $n"; exit 0
fi
[ -z "$*" ] && { echo "REFUSE: run by groups, separately and in order (A-44 d): ex1, ex2, ex3; ex2t alone"; exit 2; }
mkdir -p "$LOG"; G="$*"; PARTS=$(expand $G)
if echo "$PARTS" | grep -q '^EX1_' && echo "$PARTS" | grep -q '^EX2_'; then
  echo "REFUSE: EX1 and EX2 in one call (EX2_lsq needs EX1-all.json): run ex1, then ex2"; exit 2; fi
P="${P:-4}"; NT="${NT:-2}"
if echo "$PARTS" | grep -q '^EX2t_'; then
  [ "$(echo $PARTS | wc -w)" -eq 1 ] || { echo "REFUSE: EX2t must run alone" | tee -a "$LOG/ex-all.log"; exit 2; }
  P=1; NT=1
  if pgrep -f 'python.*(run_e[cqsx][0-9]*|ex2_timing|ex3_probe|ex1_forecast|ex_probe)\.py' >/dev/null; then
    echo "$(date '+%F %T') REFUSE: other experiment processes running" | tee -a "$LOG/ex-all.log"; exit 3; fi
  ps -Ao pcpu=,comm= | awk '$1>5' > "$LOG/ex-EX2t-ps-before.txt"
fi
run_part() {
  local p="$1" c rc; c=$(cmd "$p") || { echo "$(date +%T) $p UNKNOWN" >> "$LOG/ex-all.log"; return 9; }
  ( cd "$ROOT" && TORCH_NUM_THREADS=$NT OMP_NUM_THREADS=$NT perl -e 'alarm shift; exec @ARGV' "$TMAX" "$PY" "$S/"$c ) \
    > "$LOG/ex-$p.log" 2>&1
  rc=$?; echo "$(date +%T) $p rc=$rc" >> "$LOG/ex-all.log"; return $rc
}
RC=0; i=0; pids=""
echo "$(date '+%F %T') START P=$P NT=$NT TMAX=$TMAX parts: $(echo $PARTS)" >> "$LOG/ex-all.log"
for p in $PARTS; do
  run_part "$p" & pids="$pids $!"; i=$((i+1))
  if [ $((i % P)) -eq 0 ]; then for q in $pids; do wait "$q" || RC=1; done; pids=""; fi
done
for q in $pids; do wait "$q" || RC=1; done
echo "$PARTS" | grep -q '^EX2t_' && ps -Ao pcpu=,comm= | awk '$1>5' > "$LOG/ex-EX2t-ps-after.txt"
echo "$(date '+%F %T') RERUN DONE rc=$RC parts=$i" >> "$LOG/ex-all.log"
exit $RC
