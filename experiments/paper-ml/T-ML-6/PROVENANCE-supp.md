# T-ML-6 supp run (L = 2) — provenance (no rerun)

Run: `run_tml6_supp.py --mode supp` (cwd `experiments/grant_kan/T-ML-6`), 280/280 jobs
(7 variants × n ∈ {5,10,20,40} × seeds 1–10, target `comp2d_harm`, network [2,5,1]),
raw `raw/supp-L2.jsonl`, `raw/supp-L2-meta.json`, `raw/supp-L2.log` (untracked at the time of writing).

## Code

- `supp-L2-meta.json:provenance`: commit `2b78e2fd02d1290a58db353ed7509bb113685917`, branch
  `grant-kan-synth`, `dirty: true`, start `2026-10-21T18:03:42Z` (21:03:42 MSK, 4 s after the commit
  `2b78e2f`, 21:03:38 MSK). Last log write 2026-10-22 11:58:19 MSK.
- Files imported by the run (transitive local imports of `run_tml6_supp.py`):
  `experiments/grant_kan/T-ML-6/run_tml6_supp.py`;
  `experiments/grant_kan/common/{__init__,gk_harness,gk_runner,gk_targets}.py`;
  `src/{minimal_spline_basis,kan_model,kan_layer,init_schemes,competing_bases,baseline_kan,generating_exp}.py`.
- `git diff --stat 06732b3 2b78e2f -- <these files>`: only `run_tml6_supp.py` (new file, 93 lines, absent
  in `06732b3`). All other eleven files have identical blob hashes in `06732b3` (code of the T-ML-6 main
  run, see `PROVENANCE.md`) and `2b78e2f`. Hence the supp run uses the same harness, targets, runner and
  edge implementations as the main run; the only addition is the L = 2 driver.
- Dirty tree: `git diff --stat 2b78e2f -- <these files>` (working tree) and `git diff --stat 2b78e2f HEAD
  -- <these files>` are empty at the time of writing; `run_tml6_supp.py` mtime 21:02:58 MSK precedes
  the commit and the start. The dirty files are untracked raw outputs (`raw/supp-*`, `raw/AUTO-DONE`),
  not imported code. So the imported code of the run = commit `2b78e2f` (inferred from git history and
  mtimes; the dirty diff at start time is not recorded).
- Independent recomputation of the numbers placed in the supplementary: Scientific Agents
  `papers/grant-kan/paper-ml/results/T-ML-6-supp-CHECK.md`.

Reproduce: `git checkout 2b78e2f` and run the command above.

## Environment (from `supp-L2-meta.json`)

Python 3.12.4, torch 2.13.0, macOS-15.5-arm64; `torch_threads = 1` per worker.
