# T-ML-12L p2 (preregistration): error away from a local feature — amendments to p1 following criticism

English translation of the historical original. This translation is not a new preregistration.

Role 04. Version p2, 2026-10-22. Basis: `T-ML-12L-p1.md`; everything not replaced below remains in force as originally written.
Criticism of p1 (role 09): “data collection (flag `--region-errors`) is ready; before computation, there are 3 major issues in the protocol and
`analyse_region12.py`.” **Recorded before the full T-ML-12 run and before reading any of its outcomes.**
The data format is unchanged (the row tag remains `region_addendum = "T-ML-12L-p1"`); the comparison node,
verification rule, wording and analysis code are amended.

## p2 change log
- **M1 — common node for a cell.** In p1, each method was taken at its own last node; an earlier-stopped method
  (ε = 1e−5 over the whole domain) was compared at a smaller P than its rival at P_max. The p1 justification (“the
  away error is no larger”) is incorrect: RMSE ≤ 1e−5 on N points implies only E_away ≤ √(N/n_away)·1e−5, not
  E_away ≤ its value at P_max. **New rule:** cell node = min of the last computed nodes of {φ̂, all global bases with an ok row};
  read all methods in the cell **at this node** (the same number of
  parameters); print the node together with each method's last node. For the descriptive comparison with
  {B, bspl3}, apply the same rule to {φ̂, B, bspl3}.
- **M2 — wording about cubic B-splines.** “Comparable”/“behave in the same way” are replaced (see Outcome wording).
- **M3 — verification (README r4).** A cell where both errors (φ̂ and its rival) < 1e−13 is a verification cell:
  exclude it from the signs and print it separately.
- **m1 — disclosure of δ.** δ = 0.1 comes from scout L (`scoutL.md`: “out = RMSE on |x−c| > 0.1”);
  δ = 0.05 and 0.2 are descriptive sensitivity checks.
- **m2 — abstract.** Only a “win” outcome may appear in the abstract. For “difference not established”,
  “equivalence” and “loss”, there is **no** locality claim in the abstract.
- **m3 — timings.** The `seconds` field of a flagged row includes one prediction on the test grid per seed;
  timings for H12 and T-ML-12c use only `t_fit`/`t_select`, not `seconds`.
- **m4 — one row per seed.** The `extra(...)` call is moved outside the fit's `try` block in `modeL12.final`; an addendum error
  is written to the same row (`region_error`), and an ok fit does not become a second (fail) row.
  Without the flag, rows are byte-identical to r13 (the same keys and values; tested).
- **m5 — subgroups.** Print the “kink” (c_hk, c_dk) and “peak” (c_hp, c_dp) subgroups descriptively: a smooth peak
  of width 0.1 is not a singularity, and global bases can win on it.
- **m6 — outcomes.** Equivalence is also checked when the number of nonzero signs ≤ 5 but the number of cells ≥ 6;
  log(0) is excluded; the `if a` error in the descriptive part (zero discarded as “false”) is corrected.
- **m7 — failed seeds.** Exclude them from the median (a cell with < 6 ok seeds has “no data”); this differs from H12,
  where a failed seed blocks the node.

## Node, rival, test (replaces §2 “P nodes” (a) and the node-related part of §3 in p1)
Cell = class-C target. Cell node = min of the last computed nodes of {φ̂, cheb, fourier, fourier_per, rbf}
(over methods with ok rows). Rival = argmin median E_away(0.1) RMSE among global bases
**at the cell node**. ρ_L = E_rival/E_φ̂; the sign is determined by log ρ_L; a tie uses relative 1e−12; verification means both
errors < 1e−13. Thresholds and the common outcome rule remain as in p1 (n = 12 → ≥ 10; … n = 6 → 6/6; n ≤ 5 is
“not testable”; equivalence means the median and ≥ 95 % CI within [0.8; 1.25] with ≥ 6 cells).
The locality claim relies **only** on HL; H12-G is not used for it.

## Outcome wording (replaces §4 in p1; frozen before computation)
- **HL win:** “Away from a kink or a narrow peak (|x − c| > 0.1) the error of minimal-spline edges is
  smaller than that of the best of the Chebyshev, Fourier and RBF edges in k of n targets (sign test, p = …)
  at the same number of parameters. This locality is shared by all local bases: cubic B-spline edges reach
  errors of the same order or smaller away from the singularity (median ratio B3/ms = … [CI …]).”
  If the upper CI bound for B3/ms < 1, replace the second sentence with: “cubic B-spline edges are more
  accurate away from the singularity (median ratio B3/ms = … [CI …]).”
- **HL “difference not established”** and **equivalence** remain as in p1; neither goes into the abstract.
- **HL loss** remains as in p1; there is no locality claim in the abstract.
- **Comparison with B/bspl3 (always, descriptive):** “cubic B-spline edges reach errors of the same order or
  smaller (median ratio B3/ms = … [CI …])” or, if the upper CI bound < 1, “cubic B-spline edges are more
  accurate away from the singularity (…)”. A claim of an advantage of φ̂ over B3 is prohibited for any outcome.

## Implementation (branch grant-kan-p8, local)
- `modeL12.final`: `extra` outside the fit's `try`; an addendum error → `region_error` in the same row.
- `analyse_region12.py`: `node_rows`, `common_node`, `compare` (verification, no log 0), `hl_cells` at the common
  node, `outcome` (m2: `abstract_allowed` only on a “win”; m6), `descriptive(group, kind)`
  (the group's own common node, kink/peak subgroups), `local_wording` (M2).
- Tests `tests/test_grant_region12.py`: M1 (common node), M3 (verification), m4 (one row per seed on an addendum
  error; unflagged rows have exactly the r13 keys), m5, m6.
- The running pilot r13 (PID 55812) is unaffected: the driver imports `modeL12` once when the pool starts
  (`multiprocessing.Pool`, fork), so the file on disk does not affect the running process; unflagged behaviour
  is unchanged.
- The full-run command is unchanged (`--region-errors`, see `results/T-ML-12-launch.md`); analysis:
  `analyse_region12.py raw/L/full.jsonl --json raw/L/full-region12.json`.
