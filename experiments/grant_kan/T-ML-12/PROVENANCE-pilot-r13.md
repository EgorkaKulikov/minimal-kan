# Provenance (2026-10-21T21:55:07Z)

- repository: `/Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/p8`
- commit: `cebf546253f09e7717bea8abfdd9516c953ed6b5` (branch `grant-kan-p8`)
- dirty: True (tracked changes: False)
- command: `cd /Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/p8 && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src /Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python experiments/grant_kan/T-ML-12/scripts/run_tml12.py --mode pilot --nproc 2  (PID 55812, started 2026-10-21 20:56:00 MSK)`
- python 3.12.4 (`/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python`); torch 2.13.0, numpy 2.5.2, scipy 1.18.1, mpmath 1.3.0, pandas 2.3.3, matplotlib 3.11.1
- platform: macOS-15.5-arm64-arm-64bit, 8 CPUs
- env: OMP_NUM_THREADS=None, MKL_NUM_THREADS=None, OPENBLAS_NUM_THREADS=None, VECLIB_MAXIMUM_THREADS=None, PYTHONPATH=None

## Note

Written while the run is in progress (stamp time above), NOT at its start. The pilot started at 20:56:00 MSK; HEAD then was 39c28e2 (committed 20:54:16). Pool workers (spawn, persistent) import grant_bench modules once at start, so the loaded code is 39c28e2; later commits (92eb850, b0346aa, 214c01c, 7fa143d, c05a1bc, ...) were made during the run. The per-row fields commit/dirty in raw/L/pilot-r13.jsonl are HEAD and 'git diff --quiet' at the time each row is written (_git() in run_tml12.py), not the code that produced the row: rows carry 39c28e2 (206), 92eb850 (148), b0346aa (15), 7fa143d dirty (14). Full run (launch_after_gates_r13.sh) not started yet; it must be stamped at launch.

## git status --porcelain

```
?? experiments/grant_kan/T-ML-12/raw/L/
?? experiments/grant_kan/T-ML-12/raw/scout/
?? experiments/grant_kan/T-ML-12/scripts/after_pilot_r13.sh
?? experiments/grant_kan/T-ML-12/scripts/launch_after_gates_r13.sh
?? experiments/grant_kan/T-ML-12/scripts/scout12.py
?? experiments/grant_kan/scouts/
```

## Untracked code (sha256)

- `experiments/grant_kan/T-ML-12/scripts/after_pilot_r13.sh` 61d551ce9fc15bd6e7e702bdfdbfd1c81bd17d636f9aa48925e432d45c51bc05
- `experiments/grant_kan/T-ML-12/scripts/launch_after_gates_r13.sh` 1101560ed58689296aa3ef10a30293d27868d9c425e278ab93f51ddcf2c1947b
- `experiments/grant_kan/T-ML-12/scripts/scout12.py` d92404a1d33c1fe4e7d2b78ee4532a95f239ca86a96529956c8005c18837a275

Tracked diff vs HEAD: `none`.
