# T-ML-3-rest — provenance

- Code of the run: worktree `minimal-kan-wt/synth`, run metadata `commit=2b78e2f, dirty=true`.
- `tml3_p6.py` and `run_tml3_edges.py` are byte-identical to the pilot's and to `git show d1f74ea`;
  `git diff d1f74ea 59153d9 -- src/ common/` is empty; commits d1f74ea..2b78e2f touch only T-ML-6 and T-ML-8.
  Hence the T-ML-3 code equals the pilot's (d1f74ea) — verified by the independent validator
  (`papers/grant-kan/paper-ml/results/T-ML-3-rest-VALIDATION.md`, item 4).
- Difference from the pilot: torch_threads = 1 (pilot: 6). Results are float64; thread count does not
  change the admission decision (0/6 admitted).
- Raw data committed: 59153d9 (synth).
