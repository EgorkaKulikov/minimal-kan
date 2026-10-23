#!/bin/bash
# Re-run of the year-1 experiments of papers/new-kan1 on branch grant-kan-rerun.
# Lanes 1-3 measure errors only and run in parallel; the timing-sensitive
# scripts (E13, E14, E3) run afterwards in isolation.
# GRANT_Y1_ONLY=1 removes the year-2 boundary-layer targets e^{-k(u+1)}
# from E9 (category C) and E810 (part D).  E11 is not run.
set -u
cd "$(dirname "$0")/../scripts"
P=${PY:-python}   # interpreter: env PY (e.g. PY=<repo>/.venv/bin/python), default python on PATH
L=../rerun-logs
R=../raw
export GRANT_Y1_ONLY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p $L
run() {  # run <script> <stdout-file>
  local s=$1 o=$2 t0 t1
  t0=$(date +%s)
  "$P" -u "$s" > "$o" 2> "$L/${s%.py}.err"
  local rc=$?
  t1=$(date +%s)
  echo "$s rc=$rc wall=$((t1-t0))s" >> $L/timing.log
}
lane1() {
  run run_E1.py $R/E1-run.txt
  run check_anomalies.py $R/anomalies.txt
  run run_E2.py $R/E2-run.txt
  run run_e4_shape.py $L/e4-shape.out
  run run_e4_tolerance.py $L/e4-tolerance.out
  run run_e4_two_regimes.py $L/e4-two-regimes.out
  run run_e7_amplitude.py $L/e7-amplitude.out
  run run_e7_aggregation.py $L/e7-aggregation.out
  run run_e7_diag.py $L/e7-diag.out
}
lane2() {
  run run_e5b_identity.py $R/E5b-identity.txt
  run run_e5_multidim.py $R/E5-multidim.txt
  run run_e5b_depth.py $R/E5b-depth.txt
  run run_e6_interpret.py $R/E6-interpret.txt
}
lane3() {
  run run_e8_shape.py $L/e8-shape.out
  run run_e810_fixups.py $L/e810-fixups.out
  run run_e9_competing.py $L/e9-competing.out
  run run_e12_hetero.py $L/e12-hetero.out
  run run_e12_revision.py $L/e12-revision.out
  run run_e15_stability.py $R/E15-stability.txt
  run run_e15_scale.py $R/E15-scale.txt
  run run_e16_structure.py $R/E16-structure.txt
  run run_e16_l2_seeds.py $R/E16-l2-seeds.txt
}
echo "start $(date)" > $L/timing.log
lane1 & lane2 & lane3 & wait
echo "parallel lanes done $(date)" >> $L/timing.log
# timing-sensitive, isolated
run run_e14_timing.py $L/e14-timing.out
run run_e13_direct.py $L/e13-direct.out
run run_e13_matched.py $L/e13-matched.out
run run_e3_cost_v3.py $L/e3-cost-v3.out
run run_e3_order_control.py $L/e3-order-control.out
echo "ALL DONE $(date)" >> $L/timing.log
touch $L/DONE
