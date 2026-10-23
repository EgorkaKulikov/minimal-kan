# T-ML-8 full run and controls — provenance (reconstructed 2026-10-22, no rerun)

Both runs: `run_tml8_ep_et.py` (cwd `experiments/grant_kan/T-ML-8`), worktree `minimal-kan-wt/synth`,
branch `grant-kan-synth`. The runner imports only `common/gk_harness.py`, `common/gk_targets.py`,
`common/gk_runner.py` (and through `gk_harness` the modules of `src/`).

## Full run (`--mode full`, 490/490 jobs)

- Raw: `raw/full.jsonl`, `raw/full-lsq.json`, `raw/full-meta.json`, `raw/full.log`, committed in
  `aeea296` (2026-10-21 11:50:47 +0300); analysis `raw/analysis.json` (final version `a3cf85f`).
- `full-meta.json:provenance`: commit `a7039812b70b891e21c8b6bd0f419ce80d3ad18f`, `dirty: true`,
  start `2026-10-21T06:39:11Z` (09:39:11 MSK, 2 s after the commit `a703981`), `torch_threads = 6`.
- **Dirty diff: not recoverable** (no stash, the reflog has no intermediate state, the run did not save
  `git diff`). What is known:
  - no commit between `a703981` and `a09d56b` touches `run_tml8_ep_et.py`, `common/` or `src/`
    (`git log a703981..a09d56b` on these paths: only `a09d56b`); mtimes of `common/*.py` (≤ 09:25:19)
    and `src/*.py` (08:43:32) precede the commit, so these imported files equal their `a703981` content;
  - `a09d56b` changes `run_tml8_ep_et.py` only by adding `--mode controls` (new `lsq_controls`, new
    branch in `main`, `choices` extended); the `full` path is unchanged;
  - the files committed next (`4379f9c`: `tml3_p6.py`, `gate_s25.py`, T-ML-3 raw; `aeea296`:
    `analyse_tml8.py`, T-ML-8 raw) are not imported by the runner.
  - Hence, as far as git history shows, the imported code equals `a703981`; the dirty files were
    non-imported files (T-ML-3 work in progress, raw outputs). This is an inference, not a recorded diff.

## Controls (`--mode controls`, 280/280 jobs)

- Raw: `raw/controls-lsq.json`, `raw/controls-meta.json` (committed in `a3cf85f`);
  `raw/controls.jsonl`, `raw/controls.log` committed 2026-10-22 together with this file.
- `controls-meta.json:provenance`: commit `a09d56baf7ac7a61358d6b953650a1cd3202f4fe`, `dirty: true`,
  start `2026-10-21T09:18:19Z` (12:18:19 MSK, 3 min after `a09d56b`), `torch_threads = 1`;
  the log ends `280/280` (13:33:44 MSK).
- **Dirty diff: not recoverable**; known: the next commits `d1f74ea` (T-ML-3 `tml3_p6.py`, tests,
  `lbfgs-fix/`) and `a3cf85f` (`analyse_tml8.py`, `analysis.json`, controls LSQ/meta outputs) contain no
  file imported by the runner; `run_tml8_ep_et.py`, `common/`, `src/` are unchanged after `a09d56b`.
  Inference: imported code = `a09d56b`.
- Validation: Scientific Agents `papers/grant-kan/paper-ml/reviews/validation-T-ML-8-controls.md`.

## Environment (meta files and the venv)

Python 3.12.4 (`minimal-kan/.venv`), torch 2.13.0, numpy 2.5.2, scipy 1.18.1, mpmath 1.3.0;
macOS-15.5-arm64 (8 CPUs).

Reproduce: full — `git checkout a703981`, `python run_tml8_ep_et.py --mode full` (nproc as in
`full.log`); controls — `git checkout a09d56b`, `python run_tml8_ep_et.py --mode controls`.
