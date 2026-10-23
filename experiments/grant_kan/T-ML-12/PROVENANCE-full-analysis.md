# Provenance (2026-10-22T14:45:19Z)

- repository: `/Users/egorkulikov/Documents/CourseWorks/minimal-kan-wt/p8`
- commit: `5f5b89b1ec37ecbe94013ab2808077716fbbd845` (branch `grant-kan-p8`)
- dirty: True (tracked changes: True)
- command: `PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/grant_kan/T-ML-12/scripts/analyse_tml12_L.py --mode full --hypotheses; python experiments/grant_kan/T-ML-12/scripts/analyse_region12.py experiments/grant_kan/T-ML-12/raw/L/full.jsonl --json experiments/grant_kan/T-ML-12/raw/L/full-region12.json`
- python 3.12.4 (`/Users/egorkulikov/Documents/CourseWorks/minimal-kan/.venv/bin/python`); torch 2.13.0, numpy 2.5.2, scipy 1.18.1, mpmath 1.3.0, pandas 2.3.3, matplotlib 3.11.1
- platform: macOS-15.5-arm64-arm-64bit, 8 CPUs
- env: OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1, PYTHONPATH=src

## Note

post-run stamp of the T-ML-12 full run (run finished 17:23 MSK 2026-10-22; 1870 rows, all ok, all region_addendum=T-ML-12L-p1). Analysis code = HEAD 9f068a3 (analyse_tml12_L.py, analyse_region12.py unmodified). Tracked diff = gen_common.py table wrapper fix (paper generators only; analysis untouched). Start-of-run stamp: full.md/full.json.

## git status --porcelain

```
 M experiments/grant_kan/paper_gen/gen_common.py
 M tests/test_paper_gen.py
?? experiments/grant_kan/T-ML-12/full.json
?? experiments/grant_kan/T-ML-12/full.md
?? experiments/grant_kan/T-ML-12/raw/L/after_pilot_r13.log
?? experiments/grant_kan/T-ML-12/raw/L/full-analysis.json
?? experiments/grant_kan/T-ML-12/raw/L/full-region12.json
?? experiments/grant_kan/T-ML-12/raw/L/full-times.json
?? experiments/grant_kan/T-ML-12/raw/L/full.jsonl
?? experiments/grant_kan/T-ML-12/raw/L/full.log
?? experiments/grant_kan/T-ML-12/raw/L/launch-decision.txt
?? experiments/grant_kan/T-ML-12/raw/L/launch_full_checked.log
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13-analysis.json
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13-gates.txt
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13-times.json
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13.jsonl
?? experiments/grant_kan/T-ML-12/raw/L/pilot-r13.log
?? experiments/grant_kan/T-ML-12/scripts/after_pilot_r13.sh
?? experiments/grant_kan/T-ML-12/scripts/launch_after_gates_r13.sh
?? experiments/grant_kan/T-ML-12c/chain_12c_then_11.log
?? experiments/grant_kan/T-ML-12c/chain_12c_then_11.nohup
```

## Untracked code (sha256)

- `experiments/grant_kan/T-ML-12/scripts/after_pilot_r13.sh` 61d551ce9fc15bd6e7e702bdfdbfd1c81bd17d636f9aa48925e432d45c51bc05
- `experiments/grant_kan/T-ML-12/scripts/launch_after_gates_r13.sh` 1101560ed58689296aa3ef10a30293d27868d9c425e278ab93f51ddcf2c1947b

Tracked diff vs HEAD: `PROVENANCE-full-analysis.diff`.
