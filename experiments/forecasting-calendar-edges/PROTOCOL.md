# forecasting-calendar-edges (former T-ML-11): calendar edges for long-term forecasting (ETTh1, ETTm1)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

This experiment was declared and frozen before its pilot and its full run under the ID **T-ML-11**. The binding
protocol is a chain of the author's working protocols (not published; written in Russian before the run); this page only points to them and quotes the hypothesis and the decisions. Nothing here amends the
protocol.

## Binding files (later amends earlier)
- `T-ML-11.md` (r4) -- question, TSLib protocol (window 96, label_len 48, H in {96, 192, 336, 720}, ETT split
  6:2:2, normalisation on the training part, MSE / MAE on normalised data, setting M, channels independent),
  test windows `drop_last = False`, seed patch, model (L = 1), arms A-D; dead ends `T-ML-11.dead-ends.md`;
- `T-ML-11-p2.md` -- hypothesis H11, outcomes and pre-written wordings, pilot, length check (rule 12);
- `T-ML-11-p3.md` -- budget, code, risks; `T-ML-11-p5.md` -- amendments after implementation (lag domain
  [-6, 6], TSLib native checkpoint by validation loss with early stopping for all models);
- `T-ML-11-p6.md` -- **seeds 1-10** for every arm and baseline of the full run (rule 3: models with L >= 2);
- `T-ML-11-p7.md` -- reserve step (iii): PatchTST on ETTm1 with seeds 1-3 (compute cost only);
- `T-ML-11-p8.md` with section **p8d** (author, 2026-10-23 17:09) -- transformers "as reported" (below);
- `T-ML-11-p9.md` -- the missing outcome row "A vs B equivalent / not established x A vs C loss" (added after
  the outcomes were known; disclosed there) and the caveats of the secondary comparisons;
- outcome rule: `README.md` of the protocols ("Outcome rule"), `README-p11.md`.

## Question (`T-ML-11.md`)
Does a T-edge with a period of 24 h / 7 d on the calendar input improve the TSLib forecast compared with a
B-edge on the same input and with no calendar input?

## Historical hypothesis H11 (`T-ML-11-p2.md:3-8`, quoted)

The inference rule below is retained as a protocol record, not used by the current analysis.

"Primary comparisons: A versus B and A versus C in MSE. Unit -- cell (dataset x H), value -- median MSE over
seeds 1-5 [p6: 1-10] ... two-sided sign test over 8 cells, Holm over 2 primary comparisons (first
threshold 0.025 => sign 8/8 required, p = 0.0078). Equivalence: median r and its 95 % interval ... inside
[0.8; 1.25]. A versus D and versus baselines are secondary ... H11: A wins in both primary comparisons; refuted if
A loses to B. No SOTA claim is made for any outcome."
r = MSE_rival / MSE_A (> 1 favours A).

## Design (as run; `T-ML-11.md`, p5, p6, p7, p8d)
- Model (L = 1): 96 lags of a channel on B-edges (n = 10 on [-6, 6], residual SiLU) + the `timeF` calendar
  of the **first forecast step only** (`x_mark_dec[:, label_len, :]`); calendar edges on [-0.5, 0.5], n = 5;
  gamma from the period, not trained: HourOfDay 2*pi*23/24, DayOfWeek 2*pi*6/7.
  Arm A: HourOfDay / DayOfWeek on T-edges, other calendar features on B-edges; B: all calendar on B-edges
  (P(A) = P(B)); C: no calendar; D: HourOfDay / DayOfWeek as (sin, cos) features through `nn.Linear`.
- Training (arms): TSLib `Exp_Long_Term_Forecast`, Adam, lr 1e-4, batch 32, patience 3, `lradj type1`,
  10 epochs; baselines with the official hyperparameters of the pinned scripts.
- Pinned code: TSLib `4e938a1767106324dd753b2a44832bf870a0252e`, TimeKAN
  `3a7c366a9e8547fd8840c5d27f25ee3e30615e33`, patches `historical external manuscript source (not included)/T-ML-11/patches/` (seed, CalendarKAN
  wrapper, instrumentation, TimeKAN seed + test drop_last); data sha256 in `../DATA-MANIFEST.sha256`.
- Full run (tag `full`): 8 cells x {A, B, C, D, DLinear} x seeds 1-10 (type1, 10 epochs); supp block
  (length check of the pilot triggered): ETTh1 x 4 H x A-D x seeds 1-10, cosine, 20 epochs; rerun of
  iTransformer and TimeKAN on ETTh1 x H96, seeds 1-10 (supplementary only).

## Decisions p8 / p8d / p9 (quoted or summarised from the files)
- **p8d, item 1:** "under matched conditions -- arms A-D and DLinear (8 cells, seeds 1-10); PatchTST,
  iTransformer, TimeKAN -- 'as reported' on both datasets; completed ETTh1 x H96 reruns (iTransformer and
  TimeKAN, 10 seeds each) -- supplementary comparison (without a tolerance, test, p, or conclusion)". The reported
  numbers (window 96) are copied verbatim from p8, "Published numbers".
- **p8d, item 4:** frozen table caption (English), printed by the analysis without its last sentence (removed
  in the manuscript after cold read r2; the former script records this).
- **p8d, item 6:** models with L >= 2 take part in no comparison with a conclusion.
- **p9:** new outcome row (A vs B equivalent / not established x A vs C loss) with a frozen English body
  sentence (X = -X_vs_C in percent); supplementary sentence on the schedule; secondary comparisons A vs D
  and A vs DLinear are "secondary observation" with caveats (D: `nn.Linear` default init ~5x the edge scale;
  DLinear: undertrained KAN arms under type1); `wording()` is exhaustive -- an undeclared pair raises.

## Analysis (`analysis.yaml`, kind `forecasting-t11`)
The maintained analysis checks completeness (seeds 1-10 per required cell x method and equal test
windows) before reporting counts of cells favouring each arm, median MSE ratios and descriptive IQRs.
Within each dataset, different horizons use overlapping observations from the same test split, so the
eight cells are not independent replicates. The analysis does not report significance, equivalence,
p-values or sign confidence intervals. The retired inferential JSON fields are null; `inference_note`
explains why. The reported numbers, supplementary rerun and three LaTeX tables are unchanged. The
original analysis and its seal remain in `results/reference/`.
