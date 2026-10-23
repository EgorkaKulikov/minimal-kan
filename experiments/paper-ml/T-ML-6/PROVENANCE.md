# T-ML-6 full run — provenance (reconstructed 2026-10-22, no rerun)

Run: `run_tml6_deriv.py --mode full --nproc 3` (cwd `experiments/grant_kan/T-ML-6`), 1680/1680 jobs,
raw `raw/full.jsonl`, `raw/full-lsq.json`, `raw/full-S.json`, `raw/full-meta.json`, `raw/full.log`;
raw committed in `8cdb918` (2026-10-21 20:13:46 +0300).

## Code

- `full-meta.json:provenance`: commit `aeea296723d7084e4047a82af912a7e3c07b3639`, branch
  `grant-kan-synth`, `dirty: true`, start `2026-10-21T09:05:00Z` (12:05:00 MSK).
- **Code of the run = commit `06732b3`** (12:06:31 MSK, 1.5 min after the start). The only tracked
  code change between `aeea296` and `06732b3` is `experiments/grant_kan/T-ML-6/run_tml6_deriv.py`
  (stop and report point on TRAINING RMSE, `metric="train"`; protocol label `r3+p5+p6`). Its mtime
  (11:57:11 MSK) precedes the start, so the run imported the edited file.
- Dirty diff, recovered: `PROVENANCE-full.diff` next to this file
  (= `git diff aeea296 06732b3 -- experiments/grant_kan/T-ML-6/run_tml6_deriv.py`, 32 lines).
- `experiments/grant_kan/common/`, `src/`, `tml6_mpref.py`: identical in `aeea296` and `06732b3`
  (empty `git diff --stat`), unchanged up to `8cdb918`.
- Other dirty files at the start (T-ML-3/T-ML-8 raw data, `tml3_p6.py` edits that became `d1f74ea`)
  are not imported by `run_tml6_deriv.py`.
- Independent confirmation: Scientific Agents `papers/grant-kan/paper-ml/results/T-ML-6-VALIDATION.md`
  §3 identified the same diff and reproduced 5/5 jobs bitwise from `8cdb918` (code = `06732b3`).

Reproduce: `git checkout 06732b3` (or any commit up to `8cdb918`) and run the command above.

## Environment (from `full-meta.json` and the venv)

Python 3.12.4 (`minimal-kan/.venv`), torch 2.13.0, numpy 2.5.2, scipy 1.18.1, mpmath 1.3.0;
macOS-15.5-arm64 (8 CPUs); `torch_threads = 1` per worker; 3 worker processes (`spawn`).
