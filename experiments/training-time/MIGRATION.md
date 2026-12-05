# Migration of E14 -> experiments/training-time

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.
Former source: `experiments/paper-ml/E14/scripts/run_e14_timing.py (raw: archive/experiments/raw/E14-timing.json.c61f005.superseded, paper-ml/E14/raw/rerun2-E14-{tdef,t1}/; table: paper-ml/E14/tables/table-e14-timing.tex)`.
## Criterion 1: analysis of the stored raw data
The stored raw data and the stored table (`experiments/paper-ml/E14/tables/table-e14-timing.tex`, tab:e14-timing
and tab:e14-tolerance) come from **different runs**. Which run gives the stored table was checked number by number:

| run (config `runs.<name>`) | file | threads | gives the stored table? |
|---|---|---|---|
| `c61f005` | `archive/experiments/raw/E14-timing.json.c61f005.superseded` (commit c61f005) | 6 | **yes, byte for byte** |
| `rerun2-tdef` | `paper-ml/E14/raw/rerun2-E14-tdef/E14-timing.json` (= root `raw/E14-timing.json`, `cmp`) | 6 (default) | no |
| `rerun2-t1` | `paper-ml/E14/raw/rerun2-E14-t1/E14-timing.json` | 1 | no |

The table has been unchanged since commit c61f005 (`git show c61f005:experiments/tables/table-e14-timing.tex`
equals the present file). The rerun commits (6b6996c, db7b93e) replaced the raw files but left the table as it was.
The table's header line "Source: experiments/raw/E14-timing.{json,txt}" therefore names a file whose content
changed later. The card says the table "reads" the root copy of tdef. That holds only for the file name, not for
the numbers: B at n=10 is 0.2715 ms in the table and in c61f005, and 0.3436 ms in tdef. The c61f005 file has no
`sign` field and no ceiling fields. The share-of-replicates column of the table equals the sign-test count
`eta_G - eta_ctrl > 0`, which the analysis recomputes from the stored replicate times.

`mkbench analyse training-time` on the three stored runs gives the following.
- For every run, the M1 summaries `t`, `warm`, `eta`, `vs_ctrl`, `sign` (where stored) and `n_coef` are
  recomputed from the stored replicate times by the former arithmetic. They are **identical (rtol 0)** to those
  stored in the file. M2 and M3 records are carried over unchanged (rtol 0).
- `results/tables/table-e14-timing.tex` from `table_run: c61f005` is **byte-identical** to the stored table after
  the `% GENERATED` line. The writer of the former table is not in the repository. Its number formats were
  reconstructed and are documented in `_e14_tables.py`. One of them: the best-RMSE column rounds twice, through
  the 4-digit value of the former log (5.1247e-8 -> 5.125e-8 -> "5.13"). `rmse_digits: log` reproduces this.
- With `table_run: rerun2-tdef` the same writer gives the table of the run that the manuscript quotes. That table
  is not stored and differs from the stored one in every time column.

Ranges from `analysis.json` (`ranges.<run>`), sign test of eta_G - eta_ctrl over 40 replicates, alpha 0.05:

| run | eta median T | eta median H | max abs eta_ctrl | sign T,H (min-max of 40) | max p (T,H) | Chebyshev faster to tol. |
|---|---|---|---|---|---|---|
| c61f005 | 2.3-5.1 % | 4.9-7.8 % | 0.8 % | 30-40 | 2.2e-3 | x1.44-2.66 |
| rerun2-tdef | 2.1-3.1 % | 4.7-7.0 % | 0.7 % | 29-38 | 6.4e-3 | x1.41-2.37 |
| rerun2-t1 | 2.1-4.5 % | 6.7-8.7 % | 2.6 % | 26-36 | 8.1e-2 | x1.24-2.45 |

Verdicts: T and H are slower than B in every cell of every run, except T at n=40 in rerun2-t1 (26/40,
p = 0.081: indistinguishable). Chebyshev is faster at n=10 and slower at n=20 and 40 in every run. In all three
runs the same cells of M2 are unreachable at n=20 (harm1d: B, H, B_ctrl at 1e-5 and 1e-7; poly1d: T, H at 1e-5
and 1e-7). Each of these cells ends at its LSQ ceiling within 0.25 % (best/E0 <= 1.0023 in both rerun2 files;
c61f005 stores no ceiling).
## Criterion 2: resample
| part | records | beyond | max_rel |
|---|---|---|---|
| M1 n_coef (c61f005) | 3 | 0 | 0 |
| M2 epochs / hits / unreachable (c61f005) | 10 | 0 | 0 |
| M2 best RMSE, cells reaching all tolerances | 6 | 0 | 1e-06 |
| M2 best RMSE, cells at the 60000-epoch cap (3g) | 4 | 4 | 0.00156 |
| M2 ceiling E0 >= 1e-12 (vs rerun2) | 6 | 0 | 4.3e-13 |
| M2 ceiling E0 < 1e-12 (3a) | 4 | 4 | 0.33 |

This is a timing experiment, so the migration criterion is (1) only, and times are not compared. As a check of
the port, the non-time quantities of all 16 cells of the c61f005 run were re-measured on `minimal_kan.{nn,basis,
baselines}` (`~/.veai/temp/mkarch/3/timing/resample.py`, about 20 min under load 19-21). The quantities are the
number of coefficients, the epochs and RMSE at which each tolerance is reached, the best RMSE, the LSQ ceiling E0
and the unreachable flags. The ceiling is compared against the rerun2 files, because c61f005 stores none. M2
values are identical in all three stored files.

- n_coef (M1, M2): identical (12 / 22 / 42 for every family).
- Epochs at the tolerances, epochs run, unreachable flags: **identical in all 10 M2 cells**.
- RMSE at the hits and best RMSE of the cells that reach every tolerance (T and Chebyshev on harm1d; B, B_ctrl and
  Chebyshev on poly1d): within rtol 1e-6.
- Best RMSE of the cells trained to the 60000-epoch cap (the tolerance is unreachable): beyond 1e-6. See the
  rule 3g table below. The rounded table values do not change (2.64e-4, 4.11e-4, 8.61e-5, 4.81e-5).
- Ceiling E0: rel <= 4.3e-13 where E0 >= 1e-12. Where E0 is at machine level (T on harm1d 9.1e-16 -> 8.6e-16;
  B on poly1d 7.8e-16 -> 1.2e-15) the values differ, and so does best/E0. That is rule 3a: compared by outcome
  only (the target lies in the space).

`tests/bench_pkg/test_training_time.py::test_quick_resample_matches` repeats this on four cheap M2 cells (both
Chebyshev cells, T on harm1d, B on poly1d), in about 7 s.

## Rules applied
- Criterion (1) only, as the brief requires for timing experiments. Times (per-epoch replicate times, warm-up, seconds to tolerance, seconds run, build times) are never compared. The blocks put them into `resample_ignore`.
- Rule 3a: the LSQ ceiling E0 below 1e-12 (two cells) is compared by outcome. The best/E0 of those cells follows the same rule.
- Rule 3g: the best RMSE of the four cells trained to the 60000-epoch Adam cap is a late-trajectory minimum. The sensitivity check is in the table below: the former code at HEAD, the former code with the initial weights scaled by (1 + 2^-50), and the new code. Verdicts, the unreachable flags and the rounded table values do not change. Precision of citation: two significant digits.
- The family frames are the stable local frames of `minimal_kan.basis` (`LocalTrig(4)`, `LocalHyp(3)`), which span the same spaces as the classical frames of the former run. For B, which has no frame switch, the former code still reproduces the stored value exactly. Rule 3v is not needed: the T/H differences are within the trajectory sensitivity (3g).

## Sensitivity check (rule 3g, perturbation 8.88e-16)
| job | stored | old | old_perturbed | new | rel_perturbation | rel_port |
|---|---|---|---|---|---|---|
| harm1d|B | 0.000264 | 0.000264 | 0.000264 | 0.000264 | 0.000521 | 3.71e-06 |
| poly1d|H | 4.81e-05 | 4.81e-05 | 4.81e-05 | 4.81e-05 | 0.000111 | 8.33e-05 |
| poly1d|T | 8.61e-05 | 8.61e-05 | 8.61e-05 | 8.61e-05 | 3.72e-05 | 0.000177 |
| harm1d|H | 0.000411 | 0.000411 | 0.000411 | 0.000411 | 0.00125 | 0.00156 |

Verdict: **chaotic (trajectory sensitivity; port shift within the perturbation range; verdicts unchanged)**.

## Decision
E14 moves to the bench as `experiments/training-time`. Criterion 1 holds for all three stored runs: the stored
summaries match at rtol 0, and the stored table is reproduced byte for byte from the c61f005 run. No stop and no
author decision are needed for the migration itself. One fact is for the author: the stored table and the
manuscript use different runs (see Text consequence).

Note on the rule 3g table: in the former code at HEAD, `core.make_generating` defaults to `stable=True` (since
2026-11-11). For T and H, "old" is therefore the former code on the stable frames, and its difference from the
stored value (1.4e-4 to 1.5e-3) has the same size as the perturbation shift. For B the former code reproduces
the stored value exactly. Its perturbation shift is 5.2e-4 and its port shift is 3.7e-6.

## Text consequence
1. **The stored table `table-e14-timing.tex` is the c61f005 run**, not the rerun2 tdef run that the manuscript
   quotes and that the card names. The table is not `\input` in the manuscript, so the manuscript text is not
   affected. Anyone regenerating the table should use `table_run: rerun2-tdef`, which gives the run behind the
   text, and should not take the stored file as the tdef table. Fix the header line of the former table
   ("Source: experiments/raw/E14-timing.{json,txt}") in phase 5: that file is now tdef.
2. The manuscript numbers (sec6-r2-global.tex:69-72; supp-body.tex:327) are reproduced from the stored rerun2
   files by `mkbench analyse`. tdef: eta medians T 2.1-3.1 %, H 4.7-7.0 %, sign test 29-38/40, p <= 6.4e-3.
   t1: H up to 8.7 %, T at n=40 26/40, p = 0.081. Chebyshev reaches the tolerances x1.41-2.37 faster (tdef) and
   x1.24-2.45 faster (t1). The text says "1.4-2.4". That is right for tdef only: t1 gives 1.24 at the low end.
   The text says "2-7 %" at six threads, which covers tdef eta medians of 2.1-7.0 %. It says "up to 9 %" at one
   thread, which covers t1 (8.7 %). It says "29 to 38 in every cell, p <= 0.007", which is right for tdef only;
   t1 gives 26-36 and p = 0.081. All of this matches `rerun2-VALIDATION.md` section 3. Precision of citation:
   the best RMSE values at the 60000-epoch cap are trajectory-sensitive at about 1e-3 relative; cite them with
   two significant digits.
3. The c61f005 run (the stored table) has T and H slower than B in every cell (30-40/40, p <= 2.2e-3). That is
   the source of the old phrase "p <= 2.2e-3 in all cells", which `rerun2-VALIDATION` already marks as no
   longer true.
