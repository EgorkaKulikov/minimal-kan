# Patches to third-party forecasting code (T-ML-11)

T-ML-11 runs on pinned upstream checkouts placed in `third_party/` (git-ignored):

| Checkout | Upstream | Commit |
|---|---|---|
| `third_party/Time-Series-Library` | https://github.com/thuml/Time-Series-Library | `4e938a1767106324dd753b2a44832bf870a0252e` |
| `third_party/TimeKAN` | https://github.com/huangst21/TimeKAN | `3a7c366a9e8547fd8840c5d27f25ee3e30615e33` |

`tools/setup_tslib.sh` does all of the following (clone, checkout, patches, TimeKAN dataset link; offline: set
`TSLIB_URL`/`TIMEKAN_URL` to local clones). By hand: apply the patches in this order (verified: the result equals the working copies used by the runs, file by file):

```sh
git clone https://github.com/thuml/Time-Series-Library third_party/Time-Series-Library
git -C third_party/Time-Series-Library checkout 4e938a1767106324dd753b2a44832bf870a0252e
for p in tslib-seed tslib-calendar-kan tslib-instrument; do
  git -C third_party/Time-Series-Library apply ../../experiments/forecasting-calendar-edges/patches/$p.patch
done

git clone https://github.com/huangst21/TimeKAN third_party/TimeKAN
git -C third_party/TimeKAN checkout 3a7c366a9e8547fd8840c5d27f25ee3e30615e33
git -C third_party/TimeKAN apply ../../experiments/forecasting-calendar-edges/patches/timekan-seed-droplast.patch
```

| Patch | Purpose |
|---|---|
| `tslib-seed.patch` | seed every RNG from `--seed`, identically for all models |
| `tslib-calendar-kan.patch` | `models/CalendarKAN.py` and its `run.py` arguments; at run time the bench replaces this file in a scratch copy of the checkout by its model on `minimal_kan.nn` (`bench/src/minimal_kan_bench/suites/forecasting_e/tslib_shim/`) |
| `tslib-instrument.patch` | per-epoch progress logging (no effect on training) |
| `timekan-seed-droplast.patch` | the same seed rule for TimeKAN; the last incomplete test batch is kept (otherwise TimeKAN is scored on fewer test windows than the other models) |

Datasets (ETTh1, ETTm1) are not part of this repository; place them under `third_party/Time-Series-Library/dataset/ETT-small/`.

**Effect of `timekan-seed-droplast.patch` on the TimeKAN score.** The patch is not neutral: it changes the
evaluation (`drop_last=True -> False` for the test loader, so the last incomplete batch of test windows is
scored, plus a different seed rule). With the patch, TimeKAN on ETTh1 at horizon 96 gives MSE 0.373
(median over seeds 1–10, IQR [0.372, 0.374]; `results/tables/tab_tml11_supp.tex`), against 0.367 reported by the
TimeKAN authors. A run of the unpatched TimeKAN under the same seeds was not made, so the part of the
difference due to the test windows and the part due to the seeds are not separated. Compare TimeKAN in
T-ML-11 with this in mind.
