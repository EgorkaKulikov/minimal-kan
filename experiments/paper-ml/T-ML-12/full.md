# Provenance (2026-10-22T04:37:40Z)

> Provenance record written at launch: paths and `PYTHONPATH=src` are those of the repository at run time
> (before the October 2026 restructure); see `experiments/PATHS-MOVED.md` for the current paths.

- repository: `/Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/p8`
- commit: `4317720db0c90b4248f24c5ea949a63151af3aac` (branch `grant-kan-p8`)
- dirty: True (tracked changes: False)
- command: `/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python experiments/grant_kan/T-ML-12/scripts/run_tml12.py --mode full --nproc 3 --region-errors`
- python 3.12.4 (`/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python`); torch 2.13.0, numpy 2.5.2, scipy 1.18.1, mpmath 1.3.0, pandas 2.3.3, matplotlib 3.11.1
- platform: macOS-15.5-arm64-arm-64bit, 8 CPUs
- env: OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1, PYTHONPATH=src

## Note

manual launch by supervisor after check_gates_r13 exit 1 on m3=2: m3 is a print-only item in protocol p12 (not a stop gate); all stop gates passed (non-ok 0, divergences 0, projection 223.4<=250)

## git status --porcelain

```
?? experiments/grant_kan/T-ML-12/raw/L/after_pilot_r13.log
?? experiments/grant_kan/T-ML-12/raw/L/launch-decision.txt
?? experiments/grant_kan/T-ML-12/raw/L/launch_full_checked.log
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13-analysis.json
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13-gates.txt
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13-times.json
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13.jsonl
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13.log
?? experiments/grant_kan/T-ML-12/scripts/after_pilot_r13.sh
?? experiments/grant_kan/T-ML-12/scripts/launch_after_gates_r13.sh
```

## Untracked code (sha256)

- `experiments/grant_kan/T-ML-12/scripts/after_pilot_r13.sh` 61d551ce9fc15bd6e7e702bdfdbfd1c81bd17d636f9aa48925e432d45c51bc05
- `experiments/grant_kan/T-ML-12/scripts/launch_after_gates_r13.sh` 1101560ed58689296aa3ef10a30293d27868d9c425e278ab93f51ddcf2c1947b

Tracked diff vs HEAD: `none`.
