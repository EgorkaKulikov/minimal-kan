# EX1 + EX2 (= EC5) + EC4 classification -- protocol (quoted, not re-stated)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Source of the protocol: the frozen plan EX of the former experiments/kan2 (frozen 2026-10-04),
`archive/docs/kan2/plans/experiment-plan-EX.md` and parts `-EX-p2.md` (EX1), `-EX-p3.md`, `-EX-p4.md`, `-EX-p9.md`
(EX2 = EC5); reports `archive/docs/kan2/reports/results-EX12*.md`. The archive is removed in phase 5; the hypotheses
are quoted in English translation below. EX3 (= EC3y) of the same plan is migrated in `experiments/target-structure-in-edges`.

## EX1 -- Gaussian RBF with a width chosen on validation (RBF-w)

Plan `-EX.md` §1 (in English translation, abridged to the design lines):
- "c grid: {0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16}. ... c* at a boundary sets `c_edge`."
- "c* is chosen separately at each level N (and each n of the dense grid): argmin E_val; if E_val ≤(1+1e-3)·min, choose smaller c.
  E_val is the E norm on the **validation** grid: 1000 points a+(i+1/3)(b−a)/1000 (+500 in the layer)"
- "**M3 (A-45, A-47 N3), θ̂ₙ cells:** c* is chosen using **noisy** validation from the same data seed q ...
  coefficients at c* and E use exact data (as in EC1)."
- "Special/B sides are taken from `raw/EC1-all.json` (hash in the stamp), without rerunning." "N_par=m+1".
  "Control: RBF c=1 with the same code matches EC1-all.json (assert)."

Hypothesis (`-EX-p2.md` L3, in English translation):

> **H-EC1-RBF.** H-EC1 cells (f2 ε∈{1e-2,1e-3}, ET(0.5,3), ET(1,5), EP(2,7), TE(20); τ∈{1e-4,1e-6}): special δ=±0.05, θ̂ (f2), θ̂ₙ (ET(1,5), EP(2,7), TE(20)) versus RBF-w (RBF-w_n by M3 in θ̂ₙ cells) gives WIN under EC1 censoring. Refuted by one PARITY/LOSS cell (A-4; band [1.5,2.5] uses dense n on both sides, with RBF-w c* reselected at each n). "Not comparable" is inconclusive. `forced_unreached` on the RBF-w side alone does **not** exclude a cell (no ceiling); both FU gives "not comparable". `ill_cond` follows m2-r3 (exclude only when strict and A-28 outcomes differ).

## EX2 = EC5 -- damped harmonic ET(1,5) on [0,4], [1,1], four quantities

`-EX-p3.md` (English translation): "Class: **ET(1,5) on [0,4], [1,1]**"; "Parametrizations: B, CB3, CHEB, RBF (c=1), RBF-w (EX1),
special δ=±0.05, special θ̂ₙ (σ=0.01, A-21 search at n=4, A-30), FOURIER (control), MLP (training only); θ* is an
'upper-bound' row." Quantities: (1) E at N_par = 12 (Adam 3000 + LBFGS 25, 10 seeds, A-4 on medians + one-sided sign
test); (2) N_tol, τ ∈ {1e-4, 1e-6} (EC1 / EX1 scans); (3) t_tol = S_tol^Adam·t_Adam + k_L·t_L with pairwise
τ_t = 2·max(med E_tr X, med E_tr Y) (A-45 B1); (4) readability e_θ^fit -- descriptive only (A-47 N2).

Hypothesis (`-EX-p4.md` L14, in English translation):

> **H-EC5.** θ̂ₙ versus B on ET(1,5): WIN or PARITY in each column E, N_tol, t_tol, with WIN in at least one;
> H-EC5 does not cover interpretability (A-47 N2). Refuted by one LOSS cell. "Not comparable" cells (including
> "neither reached") and "not testable (sign test)" with no LOSS ⇒ "undetermined". No hypothesis versus RBF-w
> (outcomes are reported).

EC4 recommendation (former `summarize_ex.py`): single outcome over the E, N_tol, t_tol cells, otherwise «depends on
parameters».

## What runs here

- EX1: task `kan2-ex`, cells `ex1:RBFw|ex1:<target>` (10 targets; RBF-w scan, RBF-w_n over data seeds 1-5 on
  ET(1,5), EP(2,7), TE(20), censored cells against the stored EC1 pairs, control RBF c=1).
- EX2: cell `ex2:lsq|ex2:ET15` (LSQ at 12 coefficients, run-level τ_t, τ_pre, c12, θ̂ₙ) and `ex2:<variant>|ex2:ET15`,
  seeds 1-10 (training + interpretability).
- **Not run:** EX2t (step timing, `ex2_timing.py`) -- suite timing_e; the analysis reads the stored
  `EX2-timing.json` for the t_tol column only. Probe / forecast scripts (`ex_probe.py`, `ex12_smoke.py`,
  `ex1_forecast*.py`, `ex1_m3_check.py`, `ex2_stlsq_check.py`, `ex_sum_sign_synth.py`, `summarize_ex.py --probe`)
  read/write `raw/probe/` which is not in the repository: historical record (see MIGRATION.md).
