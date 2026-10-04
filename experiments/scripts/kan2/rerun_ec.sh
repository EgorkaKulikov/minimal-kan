#!/usr/bin/env bash
# EC batch (plan experiment-plan-EC*.md; p4 §7: parts <=7 min, alarm 420 s). EC1 (default), EC3 (group ec3), EC3x (ec3x, A-32 post hoc), EC2 (ec2, ec2t).
# EC3: bash .../rerun_ec.sh ec3   # 37 parts EC3_<target>_<arch>_<variant> | EC3_lsq21 | EC3_init; resume by raw/EC3-<part>.json
#      (a part interrupted by TMAX is resumed by the next call; rerun 'ec3' until every part prints WROTE)
# EC2: bash .../rerun_ec.sh ec2    # 45 parts EC2_<cfg>_<var> (training, P=4, NT=2); resume per seed by raw/EC2-<cfg>_<var>.json
#      bash .../rerun_ec.sh ec2t   # 5 parts EC2t_<cfg> (timing, forced P=1, NT=1; run_ec2.py refuses if other run_ec|run_es|run_eq run)
# EC3x: bash .../rerun_ec.sh ec3x   # 4 parts EC3x_sep_221_<variant> (A-32, post hoc): run_ec3.py --save-edges, seeds 1-10,
#      P=4, NT=2 (defaults) -> raw/EC3x-<part>.json + .npz (EC3-*.json untouched); then ec3_sep_extended.py
# usage: bash experiments/scripts/kan2/rerun_ec.sh          # EC1: main parts, merge (dense n inside each run, A-29 (d))
#        bash experiments/scripts/kan2/rerun_ec.sh PART ... # selected parts
#        bash experiments/scripts/kan2/rerun_ec.sh --list   # dry run: part -> command, no fits
# PART: EC1_<tag> (all parametrizations except spec_hat) | EC1_<tag>_hat (spec_hat, A-21; not for es3a,
#       es3c, es3d, A-28 (b)) | EC1_<tag>_hatn (spec_hat_n: theta-hat on noisy data, sigma=0.01, data seeds 1-5,
#       coefficients on exact data; A-29 (a); ET15 EP27 TE20); dense n (A-29 (d)) inside every run
# resume: run_ec1.py skips (target, par[#seed]) pairs cached in raw/EC1-cache/<hash>.json
# env: P (parallel, 4), NT (threads per part, 2), TMAX (s per part, 420), PY (interpreter)
# logs: raw/logs/ec-<PART>.log; per-part lines and "RERUN DONE rc=" in raw/logs/ec-all.log
set -u
S="$(cd "$(dirname "$0")" && pwd)"
RAW="$(cd "$S/../../raw/kan2" && pwd)"
LOG="$RAW/logs"
PY="${PY:-python3}"
case "${1:-}" in ec2t) P=1; NT=1 ;; esac   # EC2-t: strictly sequential, 1 thread (plan p2)
P="${P:-4}"; NT="${NT:-2}"; TMAX="${TMAX:-420}"
# EC1 targets (plan §1, A-15), tag=spec of run_ec1.py --targets; ES3 (a), (c), (d): theta*, delta only.
EC1_T="f2e2=f2:0.01 f2e3=f2:0.001 ET053=ET:0.5,3 ET15=ET:1,5 EP27=EP:2,7 TE20=TE:20 es3b=es3b es3a=es3a:0.01 es3c=es3c es3d=es3d"
NOHATT="es3a es3c es3d"                     # tags without EC1_<tag>_hat (A-28 (b))
HATNT="ET15 EP27 TE20"                     # tags with EC1_<tag>_hatn (A-29 (a))
NOHAT="B spec spec+0.05 spec-0.05 CB3 CHEB RBF FOURIER"
# EC2 (plan p2): [1,1] configurations / variants, [2,R,1] (ES5 P1 k=2, P2 m=2) configurations / variants
EC2_1="f2e2 ET15 EP27"; EC2_V1="B theta interp spec spec_hat CB3 CHEB RBF FOURIER"
EC2_2="P1k2 P2m2"; EC2_V2="B theta interp spec CB3 CHEB RBF FOURIER mlp"
export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT VECLIB_MAXIMUM_THREADS=$NT \
       OPENBLAS_NUM_THREADS=$NT TORCH_NUM_THREADS=$NT S LOG PY TMAX EC1_T NOHAT NOHATT HATNT EC2_1 EC2_V1 EC2_2 EC2_V2

has() { case " $1 " in *" $2 "*) return 0 ;; esac; return 1; }

ec1_parts() {  # main, _hat (A-21), _hatn (A-29 (a))
  local p t
  for p in $EC1_T; do
    t=${p%%=*}; echo "EC1_$t"
    has "$NOHATT" "$t" || echo "EC1_${t}_hat"
    if has "$HATNT" "$t"; then echo "EC1_${t}_hatn"; fi
  done
  return 0
}

ec3_parts() {  # EC3 (p3, p5): main 3x2x4; competitors, oracle ([2,2,1] only); [2,1] LSQ; S6-a calibration
  local t a v
  for t in sep sepE comp; do for a in 221 241; do for v in spec spec+0.05 spec-0.05 B; do
    echo "EC3_${t}_${a}_${v}"; done; done; done
  for t in sep sepE comp; do for v in CB3 CHEB RBF; do echo "EC3_${t}_221_${v}"; done; done
  echo EC3_sepE_221_oracle; echo EC3_comp_221_oracle; echo EC3_lsq21; echo EC3_init
}

ec3x_parts() {  # EC3x (A-32, post hoc): sep [2,2,1] reruns storing first-layer edges -> raw/EC3x-<part>.{json,npz}
  local v
  for v in spec spec+0.05 spec-0.05 B; do echo "EC3x_sep_221_${v}"; done
}

ec2_parts() {  # EC2 training: cfg x variant
  local c v
  for c in $EC2_1; do for v in $EC2_V1; do echo "EC2_${c}_${v}"; done; done
  for c in $EC2_2; do for v in $EC2_V2; do echo "EC2_${c}_${v}"; done; done
}

ec2t_parts() {  # EC2-t timing: one part per cfg (variants round-robin inside)
  local c
  for c in $EC2_1 $EC2_2; do echo "EC2t_${c}"; done
}

cmd() {  # PART -> python arguments; rc 1 for an unknown part
  local tag sfx="" p r t ar v
  case $1 in
    EC2t_*) has "$EC2_1 $EC2_2" "${1#EC2t_}" || return 1; echo "run_ec2.py --timing --cfg ${1#EC2t_}"; return 0 ;;
    EC2_*) r=${1#EC2_}; t=${r%%_*}; v=${r#*_}
      if has "$EC2_1" "$t"; then has "$EC2_V1" "$v" || return 1
      elif has "$EC2_2" "$t"; then has "$EC2_V2" "$v" || return 1
      else return 1; fi
      echo "run_ec2.py --cfg $t --var $v"; return 0 ;;
    EC3x_*) r=${1#EC3x_}; has "sep_221_spec sep_221_spec+0.05 sep_221_spec-0.05 sep_221_B" "$r" || return 1
      echo "run_ec3.py --part $r --targets sep --archs 221 --vars ${r#sep_221_} --seeds 1-10 --save-edges"; return 0 ;;
    EC3_lsq21) echo "run_ec3.py --part lsq21 --targets add sep sepE comp --archs 21 --vars spec spec+0.05 spec-0.05 B"; return 0 ;;
    EC3_init) echo "run_ec3.py --part init --targets sep sepE comp --archs 221 241 --vars spec-i"; return 0 ;;
    EC3_*) r=${1#EC3_}; t=${r%%_*}; r=${r#*_}; ar=${r%%_*}; v=${r#*_}
      has "sep sepE comp" "$t" && has "221 241" "$ar" && has "spec spec+0.05 spec-0.05 B CB3 CHEB RBF oracle" "$v" || return 1
      case $v in CB3|CHEB|RBF|oracle) [ "$ar" = 221 ] || return 1 ;; esac
      [ "$v" != oracle ] || [ "$t" != sep ] || return 1
      echo "run_ec3.py --part ${t}_${ar}_${v} --targets $t --archs $ar --vars $v"; return 0 ;;
  esac
  case $1 in EC1_*) tag=${1#EC1_} ;; *) return 1 ;; esac
  case $tag in *_hat|*_hatn) sfx=${tag##*_}; tag=${tag%_*} ;; esac
  case $sfx in
    hat) if has "$NOHATT" "$tag"; then return 1; fi ;;
    hatn) has "$HATNT" "$tag" || return 1 ;;
  esac
  for p in $EC1_T; do
    [ "${p%%=*}" = "$tag" ] || continue
    case $sfx in
      hat) echo "run_ec1.py --part $tag-hat --targets ${p#*=} --pars spec_hat" ;;
      hatn) echo "run_ec1.py --part $tag-hatn --targets ${p#*=} --pars spec_hat_n --hatn ${p#*=}" ;;
      *) echo "run_ec1.py --part $tag --targets ${p#*=} --pars $NOHAT" ;;
    esac
    return 0
  done
  return 1
}

one() {  # run one part with time limit TMAX, log to raw/logs/ec-<PART>.log
  local c rc t0=$SECONDS
  c=$(cmd "$1") || { echo "PART $1 rc=2 unknown part" >> "$LOG/ec-all.log"; return 2; }
  ( cd "$S" && echo "== $(date -u +%FT%TZ) $1: $c NT=$OMP_NUM_THREADS" &&
    perl -e 'alarm shift; exec @ARGV' "$TMAX" "$PY" $c ) > "$LOG/ec-$1.log" 2>&1
  rc=$?
  echo "PART $1 rc=$rc t=$((SECONDS - t0))s :: $(tail -1 "$LOG/ec-$1.log")" >> "$LOG/ec-all.log"
  return $rc
}
export -f has cmd one

run() {  # one phase: parts in parallel (P)
  echo "== RERUN START $(date -u +%FT%TZ) P=$P NT=$NT TMAX=$TMAX n=$# parts:" "$@" >> "$LOG/ec-all.log"
  printf '%s\n' "$@" | xargs -P "$P" -n 1 bash -c 'one "$0"'
}

mkdir -p "$LOG"
case "${1:-}" in
  --list)
    for x in $(ec1_parts); do echo "$x -> $(cmd "$x" || echo NONE)"; done
    for x in EC1_es3a_hat EC1_f2e2_hatn EC1_ET15_s01 EC1_ET15_dense; do echo "negative check: $x -> $(cmd "$x" || echo NONE)"; done
    for x in $(ec3_parts); do echo "$x -> $(cmd "$x" || echo NONE)"; done
    for x in EC3_sep_221_oracle EC3_sep_241_CB3 EC3_add_221_B; do echo "negative check: $x -> $(cmd "$x" || echo NONE)"; done
    for x in $(ec3x_parts); do echo "$x -> $(cmd "$x" || echo NONE)"; done
    for x in EC3x_sep_241_B EC3x_comp_221_spec EC3x_sep_221_CB3; do echo "negative check: $x -> $(cmd "$x" || echo NONE)"; done
    for x in $(ec2_parts) $(ec2t_parts); do echo "$x -> $(cmd "$x" || echo NONE)"; done
    for x in EC2_P1k2_spec_hat EC2_f2e2_mlp EC2_P1k2 EC2t_TE20; do echo "negative check: $x -> $(cmd "$x" || echo NONE)"; done
    exit 0 ;;
  ec3) PARTS=$(ec3_parts) ;;
  ec3x) PARTS=$(ec3x_parts) ;;
  ec2) PARTS=$(ec2_parts) ;;
  ec2t) PARTS=$(ec2t_parts) ;;
  "") PARTS=$(ec1_parts) ;;
  *) PARTS="$*" ;;
esac
n=$(printf '%s\n' $PARTS | wc -l | tr -d ' ')
t0=$SECONDS
run $PARTS; rc=$?
if [ -z "${1:-}" ]; then  # phase 2: merge (cache hits, dense-n records cached) -> raw/EC1-all.json
  ALLT=$(for p in $EC1_T; do printf '%s ' "${p#*=}"; done)
  HATNS=$(for p in $EC1_T; do if has "$HATNT" "${p%%=*}"; then printf '%s ' "${p#*=}"; fi; done)
  ( cd "$S" && perl -e 'alarm shift; exec @ARGV' "$TMAX" "$PY" run_ec1.py --part all --targets $ALLT --hatn $HATNS ) \
    > "$LOG/ec-EC1_merge.log" 2>&1
  echo "MERGE rc=$? :: $(tail -1 "$LOG/ec-EC1_merge.log")" >> "$LOG/ec-all.log"
fi
echo "RERUN DONE rc=$rc n=$n wall=$((SECONDS - t0))s $(date -u +%FT%TZ)" >> "$LOG/ec-all.log"
exit $rc
