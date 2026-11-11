# EX1 + EX2 (= EC5) + EC4 classification -- protocol (quoted, not re-stated)

Source of the protocol: the frozen plan EX of the former experiments/kan2 (frozen 2026-10-04),
`archive/docs/kan2/plans/experiment-plan-EX.md` and parts `-EX-p2.md` (EX1), `-EX-p3.md`, `-EX-p4.md`, `-EX-p9.md`
(EX2 = EC5); reports `archive/docs/kan2/reports/results-EX12*.md`. The archive is removed in phase 5; the hypotheses
are quoted verbatim below. EX3 (= EC3y) of the same plan is migrated in `experiments/target-structure-in-edges`.

## EX1 -- Gaussian RBF with a width chosen on validation (RBF-w)

Plan `-EX.md` §1 (verbatim, abridged to the design lines):
- «Сетка c: {0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16}. ... c* на краю — флаг `c_edge`.»
- «c* — на каждом уровне N (и каждом n плотной сетки) отдельно: argmin E_val; при E_val ≤(1+1e-3)·min — меньший c.
  E_val — норма E на **валидационной** сетке: 1000 точек a+(i+1/3)(b−a)/1000 (+500 на слой)»
- «**M3 (A-45, A-47 N3), клетки θ̂ₙ:** c* выбирается по **зашумлённой** валидации того же зерна данных q ...
  коэффициенты при c* и E — по точным данным (как EC1).»
- «Стороны спец./B — из `raw/EC1-all.json` (хэш в штампе), без перепрогона.» «N_par=m+1».
  «Контроль: RBF c=1 тем же кодом совпадает с EC1-all.json (assert).»

Hypothesis (`-EX-p2.md` L3, verbatim):

> **H-EC1-RBF.** Клетки H-EC1 (f2 ε∈{1e-2,1e-3}, ET(0.5,3), ET(1,5), EP(2,7), TE(20); τ∈{1e-4,1e-6}): спец. δ=±0.05, θ̂ (f2), θ̂ₙ (ET(1,5), EP(2,7), TE(20)) против RBF-w (в клетках θ̂ₙ — RBF-w_n по M3) — WIN по цензуре EC1. Опровергается одной клеткой PARITY/LOSS (A-4; полоса [1.5,2.5] — плотный n обеих сторон, у RBF-w c* заново на каждом n). «Не сравнимо» не решает. `forced_unreached` только у RBF-w клетку **не** исключает (потолка нет); оба FU — «не сравнимо». `ill_cond` — как m2-r3 (исключение, только если строгий и A-28 исходы различны).

## EX2 = EC5 -- damped harmonic ET(1,5) on [0,4], [1,1], four quantities

`-EX-p3.md` (verbatim): «Класс: **ET(1,5) на [0,4], [1,1]**»; «Параметризации: B, CB3, CHEB, RBF (c=1), RBF-w (EX1),
спец. δ=±0.05, спец. θ̂ₙ (σ=0.01, поиск A-21 при n=4, A-30), FOURIER (контроль), MLP (только обучение); θ* — строка
«верхняя граница».» Quantities: (1) E at N_par = 12 (Adam 3000 + LBFGS 25, 10 seeds, A-4 on medians + one-sided sign
test); (2) N_tol, τ ∈ {1e-4, 1e-6} (EC1 / EX1 scans); (3) t_tol = S_tol^Adam·t_Adam + k_L·t_L with pairwise
τ_t = 2·max(med E_tr X, med E_tr Y) (A-45 B1); (4) readability e_θ^fit -- descriptive only (A-47 N2).

Hypothesis (`-EX-p4.md` L14, verbatim):

> **H-EC5.** θ̂ₙ против B на ET(1,5): в каждом из столбцов E, N_tol, t_tol WIN или PARITY, хотя бы в одном WIN; на
> интерпретируемость H-EC5 не распространяется (A-47 N2). Опровергается одной клеткой LOSS. Клетки «не сравнимо» (в
> том числе «не достиг никто») и «не проверяем (знаковый)» при отсутствии LOSS ⇒ «не определено». Против RBF-w
> гипотезы нет (исходы приводятся).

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
