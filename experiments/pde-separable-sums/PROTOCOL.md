# pde-separable-sums (former ES5, experiments/kan2)

Protocol: former frozen plans `archive/docs/kan2/plans/experiment-plan-ES5.md` and revisions
`experiment-plan-ES5-p2.md`, `-p3.md`, `-p4.md` (referenced by the docstrings of `experiments/kan2/scripts/run_es5.py`,
`es5_train.py`, `summarize_es5.py`); reports `archive/docs/kan2/reports/results-ES5*.md`; reproducibility notes
`docs/kan2/reproducibility/reproducibility-notes-ES5.md`.

Design (from the former scripts): model PDEs with separable exact solutions u = sum_r f_r(x) g_r(y) --
P1 heat (k = 1, 2, 3), P2 Helmholtz (m = 1, 2, 4), P3 boundary layer (eps = 0.1, 0.05, 0.02), P4 Stokes layer
(omega = 8; 2 and 32 deterministic only); network [2, 2R, 1]: first-layer edges on the generating spaces of the
exact factors (A3-spec) vs the same network with B-edges (A3-B), cubic B-spline KAN (KAN-cub) and an MLP of equal
size; 8 coefficients per edge; MSE on 2000 random points (data seed 12345), Adam 3000 steps lr 1e-3 then exactly 25
LBFGS step calls (budget x2: 6000 + 50 on P1 k=1 and P2 m=1); init N(0, 0.1^2), seeds 0-9; error E = relative L2 on
the 101x101 grid. Deterministic part: S6-a start points A3-spec(i), A3-B(i) and A1-lsq (additive class).

Hypotheses (verbatim, `experiment-plan-ES5-p2.md`):
- H-ES5.1 (верификация, ml-правило 20): A3-spec (i) без обучения даёт $E_\infty\le10^{-12}$ во всех 12 конфигурациях; опровергается одной клеткой.
- Правило сравнения (H-ES5.2, H-ES5.3): исход A-4 — по медиане парных отношений по зёрнам, не по отношению медиан. Пара годна, если в ней нет отказа (A-17) и не обе ошибки $<10^{-13}$; если ниже порога одна, отношение не вычисляется (ml-правило 7), знак пары определён, в медиане пара ранжируется как $+\infty$ (ниже порога проверяемый) или $0$ (эталон). Знаковый критерий: при $n$ годных парах лучше в $\ge k(n)$, $k=6,7,8,9,9$ для $n=6,\dots,10$ (односторонний $p\le1/64$). Конфигурация с $n<6$ — «не определено»; пары с отказом одной стороны отчитываются отдельно.
- H-ES5.2: A3-spec (ii) против A3-B на P1, P2, P4 (9 конфигураций); WIN — медиана $E_{\rm B}/E_{\rm spec}\ge2$ и знаковый критерий за A3-spec. Проверяема при $\ge3$ определённых конфигурациях, иначе «не определено». Подтверждается WIN во всех определённых; опровергается одной определённой PARITY/LOSS или REFUSAL(A3-spec) в любой из 9; REFUSAL(A3-B) — конфигурация не засчитывается.
- H-ES5.3: A1 против A3-spec (ii) — LOSS (медиана $E_{\rm spec}/E_{\rm A1}\le1/2$ и знаковый критерий за A3-spec) на P1 $k=1$, P2 $m=1$, P3 (все $\varepsilon$) — 5 конфигураций. Подтверждается LOSS во всех 5; опровергается одной PARITY/WIN или REFUSAL(A3-spec) (A-17); иначе «не определено».

Verdicts (stored, `experiments/kan2/raw/ES5-summary.txt`): «max E_inf=3.46e-15; H-ES5.1 (E_inf<=1e-12, 12 cfg):
CONFIRMED»; «H-ES5.2 determined=7 verdict: REFUTED» (6 WIN, 1 PARITY: P2 m=1); «H-ES5.3 verdict: CONFIRMED».
No new hypotheses are introduced by the migration.
