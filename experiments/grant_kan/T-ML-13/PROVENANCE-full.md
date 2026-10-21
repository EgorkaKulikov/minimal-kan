# Provenance (2026-10-21T21:55:58Z)

- repository: `/Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/t13`
- commit: `cf06a07cd39971efd07fed5de51bcaaca01cdb0f` (branch `grant-kan-t13`)
- dirty: True (tracked changes: False)
- command: `cd /Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/t13/experiments/grant_kan/T-ML-13 && ./run_full.sh  (PID 59951, started 2026-10-21 21:15:02 MSK; per cell: /Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python t13run.py {A,B,D} <cell> --tag full [--seeds 1..10], OMP/MKL/OPENBLAS/VECLIB=1, PYTHONPATH=/Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/t13/src)`
- python 3.12.4 (`/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python`); torch 2.13.0, numpy 2.5.2, scipy 1.18.1, mpmath 1.3.0, pandas 2.3.3, matplotlib 3.11.1
- platform: macOS-15.5-arm64-arm-64bit, 8 CPUs
- env: OMP_NUM_THREADS=None, MKL_NUM_THREADS=None, OPENBLAS_NUM_THREADS=None, VECLIB_MAXIMUM_THREADS=None, PYTHONPATH=None

## Note

Written while the run is in progress (stamp time above; HEAD shown is the stamp-time HEAD, which includes cf06a07 = run_pilot.sh path fix, not used by the full run). run_full.sh started 21:15:02 MSK at HEAD 2c0b073 (committed 21:14:36). Each phase is a new python process and loads the files on disk at its start: t13run.py (mtime 21:02:20), t13core.py (21:05:27), t13select.py (18:45:06), src/ (latest 20:58:27, commit 6d0bb7c) are unchanged since 2c0b073; later commits 5d5384c (analysis files: analyse_t13.py, make_tables_t13.py, t13stats.py, watch_t13.sh, tests) and cf06a07 (run_pilot.sh) are not imported by the run. Hence code of every row = 2c0b073. Rows and *_state.json carry no commit field.

## git status --porcelain

```
?? experiments/grant_kan/T-ML-13/PROVENANCE-full.json
?? experiments/grant_kan/T-ML-13/PROVENANCE-full.md
?? experiments/grant_kan/T-ML-13/raw/full_a1-251.jsonl
?? experiments/grant_kan/T-ML-13/raw/full_a1-251_state.json
?? experiments/grant_kan/T-ML-13/raw/full_a2-251.jsonl
?? experiments/grant_kan/T-ML-13/raw/full_a2-251_state.json
?? experiments/grant_kan/T-ML-13/raw/full_master.log
?? experiments/grant_kan/T-ML-13/raw/full_q1.log
?? experiments/grant_kan/T-ML-13/raw/full_q2.log
?? experiments/grant_kan/T-ML-13/raw/pilot_a1-21.jsonl
?? experiments/grant_kan/T-ML-13/raw/pilot_a1-21_state.json
?? experiments/grant_kan/T-ML-13/raw/pilot_a1-251.jsonl
?? experiments/grant_kan/T-ML-13/raw/pilot_a1-251_state.json
?? experiments/grant_kan/T-ML-13/raw/pilot_gates.json
?? experiments/grant_kan/T-ML-13/raw/pilot_lr.json
?? experiments/grant_kan/T-ML-13/raw/pilot_master.log
?? experiments/grant_kan/T-ML-13/raw/pilot_q1.log
?? experiments/grant_kan/T-ML-13/raw/pilot_q2.log
?? experiments/grant_kan/T-ML-13/raw/pilot_s_mid-edge.jsonl
?? experiments/grant_kan/T-ML-13/raw/pilot_s_mid-edge_state.json
?? experiments/grant_kan/T-ML-13/raw/smoke_s_mid-edge.jsonl
?? experiments/grant_kan/T-ML-13/raw/smoke_s_mid-edge_state.json
?? experiments/grant_kan/T-ML-13/raw/watch_t13.log
```

Tracked diff vs HEAD: `none`.
