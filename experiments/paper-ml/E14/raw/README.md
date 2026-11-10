# E14 raw data: which file is which

E14 (wall-clock training time) was rerun twice in rerun2:

| Variant | Threads | Directory | Provenance |
|---|---|---|---|
| `t1` | `OMP/MKL/VECLIB_NUM_THREADS=1` | `rerun2-E14-t1/` | `rerun2-E14-t1/PROVENANCE-rerun2-E14-t1.json` |
| `tdef` | default (variables unset) | `rerun2-E14-tdef/` | `rerun2-E14-tdef/PROVENANCE-rerun2-E14-tdef.json` |

The top-level `E14-timing.json` and `E14-timing.txt` are byte-identical copies of the **`tdef`** variant
(`rerun2-E14-tdef/`), not of `t1`. They are the files that `scripts/run_e14_timing.py` writes and that
`tables/table-e14-timing.tex` names as its source. The top-level `PROVENANCE-rerun2-E14-{t1,tdef}.json`
are byte-identical duplicates of the records inside the two directories.
