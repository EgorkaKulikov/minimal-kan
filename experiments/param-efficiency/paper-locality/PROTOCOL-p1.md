# T-ML-12L p1 (preregistration): error away from a local feature — addendum to T-ML-12

English translation of the historical original. This translation is not a new preregistration.

Role 04. Version p1, 2026-10-22. A separate addendum to T-ML-12 (files `T-ML-12-p13.md`/`README-p13.md`
and the concurrently prepared `-p14`); **no hypothesis, threshold, target, P grid, selection or stopping rule
of T-ML-12 is changed here**. The addendum adds one metric and one hypothesis HL, evaluated on the
same final fits of the full mode-L run.

## 0. Motivation and disclosure (before any outcome)
- **Thesis (approved by the author on 2026-10-22), item 2:** near kinks and peaks, the error of local edges remains
  local; this is a property of **all** local bases (cubic B-splines are no worse) — the paper must state this.
- **Origin of the idea.** Scouts L and L2 (`results/scouts/scoutL.md`, `scoutL2.md`, including the recheck with
  stable frames) are **exploratory, not protocol data** (`SCOUT-RULES.md`). They showed that outside
  a neighbourhood of a kink/jump, the error of φ̂ is orders of magnitude below Chebyshev/Fourier; B3 is no worse than φ̂. The scout targets and
  frequencies differ from the r9 targets; scout numbers do not set the thresholds here.
- **No T-ML-12 outcome has been read.** Pilot r12 rows (old frames) have not been analysed for hypotheses;
  pilot r13 is running (PID 55812), its gates have not been evaluated; neither pilot r12 nor pilot r13 records this metric.
- **Second-year boundary:** unchanged — the r9 targets are unchanged (kink 0.5|x−0.3|, peak width 0.1, no
  width/steepness scan, uniform grids, no node clustering).

## 1. Targets (from `targets12`, checked by `region12.singularity`)
| target | class | feature | centre c | coordinate |
|---|---|---|---|---|
| c_hk_{low,mid,high}, c_dk_{low,mid,high} | C (1-D) | kink 0.5·\|x−0.3\| | 0.3 | x |
| c_hp_{low,mid,high}, c_dp_{low,mid,high} | C (1-D) | peak 0.3·exp(−((x−0.2)/0.1)²) | 0.2 | x |
| a2 | A ([2,1]) | kink in the first component | 0.3 | x₁ |
| a3 | A ([2,1]) | peak in the first component | 0.2 | x₁ |

There are 12 class-C targets (hypothesis HL) + a2, a3 (descriptive only). For a peak, “feature” means
a narrow detail of width 0.1: when δ ≤ 0.1, the “away” region includes the peak tails (exp(−1) at δ = 0.1, exp(−4)
at δ = 0.2) — this is part of the setup and must be printed alongside the results.

## 2. Metric
For each final fit (seeds 1–10) of the full run, on **the same** uniform test grid as
whole-domain RMSE (`modeL12.final`: max(2000, 4P) points; for [2,1], a square grid):
E_away(δ) = RMSE and L∞ error on {|x_coord − c| > δ}, δ ∈ {0.05, **0.1** (primary), 0.2}; the number
of points is printed. A method cell = median across 10 seeds; failed seeds are excluded, and a cell with < 6 ok seeds has “no data”.
Fits are unchanged: the metric is computed from predictions of the already fitted function.

**P nodes.** (a) **P_max** of each target (1-D: 1536; a2/a3: 3072) is the primary node for hypothesis HL: all methods at
the same parameter budget; if a method's sweep was stopped before P_max by the stopping rule, use its
last computed node (stopping = ε = 1e−5 on three consecutive nodes over the whole domain — the away error is no larger),
and print this fact. (b) **P_ε(φ̂)** for ε ∈ {1e−3, 1e−5}, descriptive: E_away of every method at
`node_at_or_above(P_ε(φ̂))`; if φ̂ has not reached ε, the node is undefined and “—” is printed.

## 3. Hypothesis HL (test) and comparison with local bases (descriptive)
**HL (away from the feature, against global bases).** Cell = class-C target (12). Its rival is
**the best** global basis in G = {cheb, fourier, fourier_per, rbf} by median E_away(0.1) RMSE at P_max
(argmin, declared in advance; a tie means equality within relative 1e−12 — any tied rival can be used, with the same
sign). ρ_L = E_away(rival) / E_away(φ̂); cell sign = sign of log ρ_L (intersection–union: “+” ⇔ φ̂ is better than
**each** global basis). Exclude a cell if φ̂ or all global bases have “no data”.
Use a two-sided sign test across cells: **one hypothesis, no correction** (a separate family, not
part of the Holm families H12-B/H12-G). The common outcome rule (`README.md`, r4) applies: win/loss by the sign
test at α = 0.05; equivalence means that the median ρ_L and its ≥ 95 % sign-based CI lie within
[0.8; 1.25], with ≥ 6 cells; otherwise “difference not established”.
Thresholds (two-sided sign test): n = 12 → ≥ 10 agreeing signs; n = 11 → ≥ 10; n = 10 → ≥ 9; n = 9 → ≥ 8;
n = 8 → 8/8; n = 7 → 7/7; n = 6 → 6/6 (p = 0.031); n ≤ 5 → “not testable” (5/5 gives p = 0.0625).
δ = 0.05 and 0.2, L∞ and all pairwise ratios φ̂/each global basis are **descriptive**.

**Local bases {B, bspl3}: descriptive only, no hypothesis.** Print the same ratios
E_away(b)/E_away(φ̂) across cells, the median and CI. No statement of an advantage of φ̂ over B3 under this metric
is permitted for any outcome.

**a2, a3:** descriptive, coordinate x₁, the same δ.

## 4. Outcome wording (frozen before computation)
- **HL win:** “Away from a kink or a narrow peak (|x − c| > 0.1) the error of minimal-spline edges is
  smaller than that of the best of the Chebyshev, Fourier and RBF edges in k of n targets (sign test,
  p = …) at the same number of parameters. This locality is shared by all local bases: cubic B-spline edges
  reach comparable errors away from the singularity (median ratio … [CI …]).”
- **HL “difference not established”:** “Away from a kink or a narrow peak the errors of minimal-spline edges and
  of the best global edge do not differ significantly (k of n, p = …).” + a descriptive line about B/bspl3.
- **HL equivalence:** “… are equivalent within a factor 1.25 (median ratio …, CI …).”
- **HL loss:** “Away from a kink or a narrow peak the best global edge is more accurate than the
  minimal-spline edge in k of n targets (p = …).” In this case, no locality claim is made in the abstract.
- **Comparison with B/bspl3 (always):** “Cubic (and quadratic) B-spline edges behave in the same way away from
  the singularity (median ratio …); the effect is a property of local bases, not of minimal splines in
  particular.” Even if the median B3/φ̂ ratio > 1, this phrase must not become a claim of
  an advantage (there is no hypothesis).

## 5. Implementation
- New module `src/grant_bench/region12.py` (commit b0346aa, branch grant-kan-p8, local): `singularity`,
  `away_errors`, `extra_for`. `modeL12.final(..., extra=None)` produces the same rows as r13 by default.
- Driver flag `--region-errors` (run_tml12.py): for targets with a feature, append fields `away`
  ({δ: rmse, max, n}) and `sing` to every final row; the row is tagged `region_addendum = "T-ML-12L-p1"`.
  Without the flag, behaviour is unchanged; **the running pilot r13 (PID 55812) was launched without the flag and is unaffected** —
  the pilot loaded its code at startup.
- The full-run command in `results/T-ML-12-launch.md` has been extended with `--region-errors`.
- Tests `tests/test_grant_region12.py` (5): target list and centres against `targets12`; kink location;
  `away_errors` on artificial data; without the flag, the final row is unchanged, and with it only
  fields are added; the driver passes the flag. All grant tests: 279 passed (OMP = 1).
- HL analysis is a separate script `experiments/grant_kan/T-ML-12/scripts/analyse_region12.py` (a commit after
  b0346aa on the same branch; `analyse_tml12_L.py` is unchanged): `hl_cells` (rival = argmin median E_away(0.1)
  over global bases), `outcome` (common rule, thresholds above), `descriptive_local`. Written before reading any
  full-run outcomes; tested on artificial data. Run after the full run:
  `analyse_region12.py raw/L/full.jsonl --json raw/L/full-region12.json`.

## 6. Budget
Additional cost beyond T-ML-12: one prediction on the test grid per final fit (≤ 6144 points),
negligible compared with least squares (< 1 % of the node time). T-ML-12 stopping and truncation order are unchanged.
