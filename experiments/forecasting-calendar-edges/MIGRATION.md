# Migration of T-ML-11 -> experiments/forecasting-calendar-edges
Former source: `experiments/paper-ml/T-ML-11 (run_tml11.py, full_tml11.py, analyse_tml11.py, stats11.py; src/minimal_kan/bench/calendar_kan.py)`.

> This is the historical migration report. The maintained analysis now reports the comparisons
> descriptively (see [Analysis](PROTOCOL.md#analysis-analysisyaml-kind-forecasting-t11)). The original
> analysis remains in `results/reference/`; the raw data, seals and three tables are unchanged.

## Criterion 1: analysis of the stored raw data
PASSED (exact). `mkbench analyse forecasting-calendar-edges` on the 580 stored rows of the published run
(`historical external manuscript source (not included)/T-ML-11/raw/full.jsonl`, read in place via `task_params.legacy_raw`; all rc 0, tag `full`):
- `results/analysis.json` without the added keys (`kind`, `experiment`, `cell_stats`) equals the former
  `raw/full-analysis.json` exactly (Python `==`; `compare_json` rtol 0: 0 differences). Outcomes: A vs B
  equivalence (5/3, median r 1.0001), A vs C loss (0/8, p = 0.0078), wording key (eqne, loss) of p9, X = 1.4 %;
- `tab_tml11_arms.tex`, `tab_tml11_bases.tex`, `tab_tml11_supp.tex` byte-identical to `historical external manuscript source (not included)/T-ML-11/
  tables/` after the first line (`% GENERATED ...`; `compare_tables`: 0 differences).
`cell_stats` (per-cell medians / quartiles of MSE and MAE) is added because the former script wrote the tables
from in-memory medians that were not in its JSON; the tables are now written from analysis.json.
Analysis code: former `analyse_tml11.py` (`full`, `completeness`, `gates`, wording, LaTeX writers) and
`stats11.py` verbatim in `suites/forecasting_e/{_t11analysis,_stats}.py`; only file I/O and argparse replaced.
Test: `tests/bench_pkg/test_forecasting_calendar_edges.py::test_analysis_reproduces_stored`.
## Criterion 2: resample
| part | records | beyond | max_rel | mse |
|---|---|---|---|---|
| C ETTh1 H96 seed 1 | 1 | 0 | 0 | 0.586 |
| A ETTh1 H96 seed 1 | 1 | 0 | 0 | 0.597 |
| B ETTh1 H96 seed 1 | 1 | 0 | 0 | 0.597 |
| D ETTh1 H96 seed 1 | 1 | 0 | 0 | 0.712 |
| A ETTh1 H96 seed 2 | 1 | 0 | 0 | 0.599 |
| A ETTm1 H96 seed 1 | 1 | 0 | 0 | 0.4 |

Arms only (card / brief: transformers and baselines are not recomputed). Each job runs the pinned TSLib
`run.py` (4e938a1 + the three T-ML-11 patches, `third_party/`) from a scratch tree whose `models/CalendarKAN.py`
is the bench shim (model `suites/forecasting_e/model.py` on `minimal_kan.nn.KANLayer`); 2 threads per run as in
the full run, 2 processes, machine loaded by other executors (wall times not compared). All reported fields
(mse, mae, n_test, params, vali_last, vali_min, epochs_run, nan) equal the stored rows bit for bit (max rel 0).
Before the port, the former code (core `calendar_kan`, same TSLib) reproduced arm C ETTh1 H96 seed 1 exactly
(mse 0.5860893726348877, vali_last 0.9272345) -- the TSLib environment of `.venv` (pandas 2.3.3, sklearn 1.7.2,
torch 2.13.0) works on this machine although `pip install -e ".[tslib]"` does not resolve (known; not touched).
Why exact: the bench model draws the same initial weights in the same order (N(0, 0.1^2) coefficients on the
(n_out, n_in, n+2) grid, then Xavier-uniform base weights; `nn.Linear` of arm D unchanged) and its forward pass
equals the former one bit for bit in float64 (checked for all 8 arm x freq cases; gradients differ <= 1.4e-17,
summation order), so 10 epochs of Adam at lr 1e-4 land on the same float32 metrics. The T-edges of arm A use
`LocalTrig` (stable frame) instead of the classical core T: at gamma*h ~ 1.2 the two coincide to rounding, and
arm A seed 1 and seed 2 (ETTh1) and seed 1 (ETTm1, 5 calendar columns incl. MinuteOfHour) are exact.
Cells: ETTh1 x H96 (A, B, C, D seed 1; A seed 2) and ETTm1 x H96 (A seed 1) -- 6 runs, about 40 min wall
in total on the loaded machine (stored wall 28-118 s per run).

## Rules applied
- (3a) machine-level values: none (all reported MSE/MAE ~ 0.4-0.8).
- (3b) training experiment: reported fields compared at rel 1e-6 -- all exact; secondary trajectory fields: none in the former rows (only vali_last / vali_min / epochs_run, all equal).
- (3v) stable T frames: not needed (arm A exact with LocalTrig).
- (3g) trajectory sensitivity: not triggered (no difference to explain); `sensitivity_check` not run.
- (3) rank-deficient LSQ: not applicable (gradient training, no LSQ).
- Not recomputed (by the card and p8d): DLinear (80 rows), iTransformer and TimeKAN ETTh1 H96 (10 + 10), supp block cosine/20 epochs (160 rows) -- they enter criterion 1 only. PatchTST / iTransformer / TimeKAN of the main table are 'as reported' constants of the analysis (p8 numbers verbatim).

## Decision
Migrated. Former `experiments/paper-ml/T-ML-11/` (scripts, raw, tables, patches) untouched; raw read in
place until phase 5. The TSLib / TimeKAN checkouts stay external (`tools/setup_tslib.sh` still reads the patches
from `historical external manuscript source (not included)/T-ML-11/patches/`; moving them is phase 5). Recomputing the baselines through the bench is
possible (`task_params.recompute_baselines: true`) but was not done. CI: the quick resample test is marked
reference_platform and skips without the TSLib checkout.

## Text consequence
None for the numbers: analysis, outcomes, wording and the three tables (`generated/tml11_{arms,bases,supp}.tex`,
supp-body.tex:425-434) are unchanged byte for byte. Only provenance wording may change after phase 5: the
CalendarKAN arms are now defined on `minimal_kan.nn` (same model; T-edges in the stable local frame), and the
generator of the tables is `mkbench analyse forecasting-calendar-edges` instead of `analyse_tml11.py`.
