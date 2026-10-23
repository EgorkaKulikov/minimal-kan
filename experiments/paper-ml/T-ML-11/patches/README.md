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
  git -C third_party/Time-Series-Library apply ../../experiments/paper-ml/T-ML-11/patches/$p.patch
done

git clone https://github.com/huangst21/TimeKAN third_party/TimeKAN
git -C third_party/TimeKAN checkout 3a7c366a9e8547fd8840c5d27f25ee3e30615e33
git -C third_party/TimeKAN apply ../../experiments/paper-ml/T-ML-11/patches/timekan-seed-droplast.patch
```

| Patch | Purpose |
|---|---|
| `tslib-seed.patch` | seed every RNG from `--seed`, identically for all models |
| `tslib-calendar-kan.patch` | `models/CalendarKAN.py` (thin wrapper around `src/minimal_kan/bench/calendar_kan.py`, source dir from `MINIMAL_KAN_SRC`) and its `run.py` arguments |
| `tslib-instrument.patch` | per-epoch progress logging (no effect on training) |
| `timekan-seed-droplast.patch` | the same seed rule for TimeKAN; the last incomplete test batch is kept (otherwise TimeKAN is scored on fewer test windows than the other models) |

Datasets (ETTh1, ETTm1) are not part of this repository; place them under `third_party/Time-Series-Library/dataset/ETT-small/`.
