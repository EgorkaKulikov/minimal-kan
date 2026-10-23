#!/bin/bash
# grant-kan rerun2: E8, E810, E13, E15, E16, E5, E5b on the published code
# (origin/main d27e38e + this directory), then E14 in isolation.
# Two lanes at most (machine shared with other jobs).  Every script runs via
# run_prov.py, which refuses a dirty code tree and writes
# experiments/raw/PROVENANCE-rerun2-<name>.json.
# E13 (timing ratios) runs alone after the lanes; E14 starts only after (a) both lanes are done and (b) pid $WAIT_PID is gone.
# usage: PY=<python> WAIT_PID=60021 nohup bash run_rerun2.sh > logs/driver.log 2>&1 &
set -u
cd "$(dirname "$0")"
P=${PY:-python}
W=${WAIT_PID:-}
L=logs
mkdir -p $L
export GRANT_Y1_ONLY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r() {  # r <name> <script> <stdout-file> <outs...>  (outs relative to ../raw)
  local n=$1 s=$2 o=$3; shift 3
  "$P" run_prov.py "$n" "$s" "$o" "$@" >> $L/lanes.log 2>&1
  echo "$(date +%FT%T) $n rc=$?" >> $L/lanes.log
}
laneA() {
  r E15-stability run_e15_stability.py ../raw/E15-stability.txt E15-stability.json E15-stability.txt
  r E15-scale run_e15_scale.py ../raw/E15-scale.txt E15-scale.json E15-scale.txt
  r E8 run_e8_shape.py $L/E8.out E8-shape.json E8-shape.txt
  r E810 run_e810_fixups.py $L/E810.out E810-fixups.json E810-fixups.txt
  r E5 run_e5_multidim.py ../raw/E5-multidim.txt E5-multidim.json E5-multidim.txt
  r E5b run_e5b_depth.py ../raw/E5b-depth.txt E5b-depth.json E5b-depth.txt
}
laneB() {
  r E16-structure run_e16_structure.py ../raw/E16-structure.txt E16-structure.json E16-structure.txt
  r E16-l2 run_e16_l2_seeds.py ../raw/E16-l2-seeds.txt E16-l2-seeds.json E16-l2-seeds.txt
}
echo "start $(date +%FT%T) load=$(sysctl -n vm.loadavg)" > $L/lanes.log
laneA & laneB & wait
echo "lanes done $(date +%FT%T)" >> $L/lanes.log
# E13 measures time ratios: alone (no other job of ours), no wait for WAIT_PID
r E13-direct run_e13_direct.py $L/E13-direct.out E13-direct.json E13-direct.txt
r E13-matched run_e13_matched.py $L/E13-matched.out E13-matched.json E13-matched.txt
if [ -n "$W" ]; then
  while kill -0 "$W" 2>/dev/null; do sleep 120; done
fi
echo "wait-pid gone $(date +%FT%T) load=$(sysctl -n vm.loadavg)" >> $L/lanes.log
# E14: OMP=1 (primary, as rerun 1); then torch default threads (as c61f005, 6)
"$P" run_prov.py E14-t1 run_e14_timing.py $L/E14-t1.out E14-timing.json E14-timing.txt --load-every 5 >> $L/lanes.log 2>&1
echo "$(date +%FT%T) E14-t1 rc=$?" >> $L/lanes.log
mkdir -p ../raw/rerun2-E14-t1 && cp ../raw/E14-timing.json ../raw/E14-timing.txt ../raw/PROVENANCE-rerun2-E14-t1.json ../raw/rerun2-E14-t1/
env -u OMP_NUM_THREADS -u MKL_NUM_THREADS -u VECLIB_MAXIMUM_THREADS \
  "$P" run_prov.py E14-tdef run_e14_timing.py $L/E14-tdef.out E14-timing.json E14-timing.txt --load-every 5 >> $L/lanes.log 2>&1
echo "$(date +%FT%T) E14-tdef rc=$?" >> $L/lanes.log
mkdir -p ../raw/rerun2-E14-tdef && cp ../raw/E14-timing.json ../raw/E14-timing.txt ../raw/PROVENANCE-rerun2-E14-tdef.json ../raw/rerun2-E14-tdef/
echo "DONE rerun2 $(date +%FT%T)" >> $L/lanes.log
touch $L/DONE
