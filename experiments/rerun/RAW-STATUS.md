# Raw files of the grant-kan re-run: which version is current (2026-10-22)

The re-run (`run_all.sh`, scripts of commit `37fd735`, logs in `experiments/rerun-logs/`) overwrote 25
files in `experiments/raw/` that were committed in `c61f005` (new-kan1, 2026-09-30). The re-run outputs
are committed as the current files; the old committed content is kept next to each file as
`<name>.c61f005.superseded`.

## What the ML manuscript uses

The manuscript (Scientific Agents `papers/grant-kan/paper-ml/manuscript`, `% src:` comments) cites from
this worktree only `E0-run.txt`, `E0-matrix.json`, `e4-tolerance.txt`, `e4-tolerance-lower.json`,
`E12-hetero.json`, `E12-scan-all-n.json`. None of them was modified by the re-run (E0 bitwise, E12 scan
18/18, e4-lower 40/40: `rerun-report.md`). **None of the 25 files below is cited by a number in the
manuscript**; their items are `\TBD` placeholders (tab:e8, E13/E14/E15, E5/E5b/E16).

## The 25 files (numeric leaves compared, relative tolerance 1e-12)

| file(s) | difference vs `c61f005` | status of the new version |
|---|---|---|
| E1-run.txt, E2-run.txt | wall time and absolute JSON path only | current; errors unchanged |
| E5-multidim.txt, E5b-depth.txt, E6-interpret.txt | output path string only | current |
| E16-l2-seeds.txt, E16-structure.txt | trailing `EXIT=0` line dropped | current |
| E8-shape.json/.txt | 146 leaves differ, all timings (`seconds`, ms) | errors current; timings under load |
| E810-fixups.json/.txt | 0 numeric differences; 28 entries only in old (year-2 targets removed by `GRANT_Y1_ONLY=1`) | current |
| E9-competing.json/.txt | category C changed intentionally (boundary-layer targets removed, `GRANT_Y1_ONLY=1`) | current |
| e7-amplitude.json/.txt | 24 leaves differ, all timings | errors current; timings under load |
| E13-direct/matched.json/.txt | timings only | **timings not valid** (machine under load, rerun-report) |
| E14-timing.json/.txt | timing statistics | **not valid**: re-run on an idle machine |
| e3-cost-v3.json/.txt, e3-order-control.json/.txt | timing-based eta statistics | **not valid**: re-run on an idle machine |

Any number from E13, E14 or e3 (and E8/e7 timings) requires the idle re-run first (`rerun-report.md`,
open item 2).
