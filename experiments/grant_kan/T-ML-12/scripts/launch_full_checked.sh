#!/bin/bash
# T-ML-12 r13: replaces launch_after_gates_r13.sh (killed 2026-10-22: it launched on anything but a
# Traceback and never checked the 250 CPU-h stop). Waits for the pilot PID to exit and for
# 'GATES PRINTED' in pilot-r13-gates.txt, then runs check_gates_r13.py (results-blind: gate sections
# only). Exit 0 -> launches the full run exactly as in results/T-ML-12-launch.md s.2; exit 2 -> budget
# above 250 CPU-h, cut order written, no launch; any other exit -> failing gate written, no launch.
# 10 min after a launch, checks full.jsonl for region_addendum rows.
# Usage: nohup launch_full_checked.sh 55812 > raw/L/launch_full_checked.log 2>&1 &
set -u
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"; cd "$ROOT"
PY=/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python
PILOT_PID=${1:-55812}
S=experiments/grant_kan/T-ML-12/scripts
D=experiments/grant_kan/T-ML-12/raw/L
G=$D/pilot-r13-gates.txt
L=$D/launch-decision.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src
while kill -0 "$PILOT_PID" 2>/dev/null; do sleep 300; done
while ! { [ -f "$G" ] && grep -q "GATES PRINTED" "$G"; }; do sleep 60; done
{
echo "=== launch_full_checked.sh: pilot $PILOT_PID gone, gates seen at $(date)"
$PY $S/check_gates_r13.py
RC=$?
echo "check_gates_r13.py exit code: $RC"
if [ "$RC" -ne 0 ]; then echo "STOP: full run NOT launched (exit $RC) $(date)"; exit 0; fi
if [ -e "$D/full.jsonl" ] || pgrep -f "run_tml12.py --mode full" >/dev/null; then
  echo "STOP: full.jsonl exists or a full run is already running; not launched $(date)"; exit 0
fi
CMD="$PY $S/run_tml12.py --mode full --nproc 3 --region-errors"
nohup $CMD > $D/full.log 2>&1 &
FPID=$!
echo "full run launched: PID $FPID at $(date)"
echo "cwd: $ROOT"
echo "env: OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src"
echo "command: nohup $CMD > $D/full.log 2>&1 &"
} >> "$L" 2>&1
[ -n "${FPID:-}" ] || exit 0
sleep 600
{
echo "=== 10-minute check $(date)"
if kill -0 "$FPID" 2>/dev/null; then echo "full run PID $FPID alive"; else echo "WARNING: full run PID $FPID not alive"; fi
if [ -f "$D/full.jsonl" ]; then
  N=$(wc -l < "$D/full.jsonl" | tr -d ' ')
  R=$(grep -c '"region_addendum"' "$D/full.jsonl")
  echo "full.jsonl rows: $N; rows with region_addendum: $R"
  if [ "$N" -gt 0 ] && [ "$R" -ne "$N" ]; then echo "WARNING: rows without region_addendum"; fi
  if [ "$N" -eq 0 ]; then echo "no rows yet (first nodes not finished); re-check manually"; fi
else
  echo "full.jsonl not yet created; re-check manually (tail $D/full.log)"
fi
} >> "$L" 2>&1
