# target-structure-in-edges (former EC3 + EC3x + EX3 = EC3y, experiments/kan2)

Protocol: former frozen plans `archive/docs/kan2/plans/experiment-plan-EC-p3.md`, `experiment-plan-EC-p5.md`
(version 4; EC3) and `experiment-plan-EX-p5.md`, `experiment-plan-EX-p6.md` (EX3 = EC3y; amendments A-41, A-43,
A-46, A-47 referenced there); reports `archive/docs/kan2/reports/results-EC3*.md`, `results-EX3*.md`. EC3x is the
post hoc rerun A-32 (outside the frozen plan) that stored the first-layer edges of sep [2,2,1].

Design (from the former scripts): targets on the ES5 P1 k=2 components f = sin 2x (V_T(2)), g = e^{-4t} (V_TE(4))
on [0, pi] x [0, 1], normalised sup|u| = 1: add = f + g, sep = f g, sepE = e^{-(f+g)}, comp = sin(f+g). Networks
[2,1] (joint LSQ, deterministic), [2,2,1] and [2,4,1]: first layer quadratic minimal splines n = 8 intervals
(10 coefficients) on Trig(2(1+delta)) x TExp(4(1+delta)) (spec theta*, delta = +-0.05) or B (Poly); controls with
equal parameters per edge: cubic B n = 7 (CB3), Chebyshev degree 9 (CHEB), Gaussian RBF m = 10 (RBF), "oracle"
(spec theta* + second layer TE(1) for sepE / T(1) for comp); second layer B on the image of the S6-a start
(+20 %). Training as ES5 (suite pde_e): MSE on 2000 points (data seed 12345), init N(0, 0.1^2), Adam 3000 steps
lr 1e-3, then exactly 25 LBFGS step calls; seeds 1-10; E = relative L2 on the 101x101 grid; success E <= 1e-3.
Distance d of an edge to span{1, components}; D = max over inputs of min over live edges, minimised over the
admissible exact structures {A, Q, P} (S*); q = D / D_floor(B); D_2 of the second layer; D_init (null (iii)).
EX3 reruns sepE / comp x [2,2,1], [2,4,1] x {theta*, +-0.05, B} x seeds 1-10 with stored edges (201 points per
input) and measures D^ext over the extended families (sepE: A, Q, Q_K^t, Q_K^x; comp: A, P, P_K).

Hypotheses (verbatim, `experiment-plan-EC-p5.md`):
- **H-EC3a.** sep, sepE, comp, [2,2,1], спец. δ=±0.05, второй слой B: медиана D по успешным зёрнам ≤1e-2. Не проверяема при <5 успешных из 10 или при нарушении (iii). θ* — верхняя граница.
- **H-EC3b.** Те же цели, [2,2,1] и [2,4,1], спец. δ=±0.05 против B; второй слой B и множество структур у обеих сторон одинаковы; статистика q=D/D_floor(B). Зерно с S*=P у любой из сторон — «t не проверено», в пары не входит; число таких зёрен приводится (A-29 (в)). Клетка с медианой q_B≤2 — пол B, контроль, в гипотезу не входит. Иначе WIN: медиана q_B/медиана q_spec ≥2 и односторонний знаковый критерий q_spec<q_B по зёрнам, успешным у обеих сторон, α=0.05 (не проверяема при <5 парах). При нарушении (iii) — «не определено». Опровергается одной проверяемой клеткой без WIN.

Secondary threshold E <= 1e-2 for H-EC3a / H-EC3b: declared after the probe (A-31), reported as secondary.

Hypothesis (verbatim, `experiment-plan-EX-p6.md`):
- **H-EC3y** (A-43; sepE, comp; [2,2,1], [2,4,1]; θ*, δ=±0.05; второй слой B). Клетка проверяема при ≥5 успешных (E_test≤1e-3, A-46); «поддерживает» — медиана D^ext ≤θ_D=1e-2, ≤ медиана D/3 и (iii); «опровергает» — медиана D^ext >θ_D; медиана D^ext ≤θ_D, но > медианы D/3 — **«не определено (между порогами)»** (a). Вердикт (b): «подтверждена» — все проверяемые клетки поддерживают и их ≥2; «опровергнута» — хотя бы одна опровергает; иначе «не подтверждена, не опровергнута»; непроверяемые клетки перечисляются. (c) «Чужие» в (iii) при разных S* по зёрнам — минимум по встретившимся S*.

Verdicts (stored, `experiments/kan2/raw/EC3-summary.txt`, `EX-summary.txt`): «H-EC3a [main E<=1e-3]: testable 2/6,
fails 2, holds 0»; «H-EC3b [main E<=1e-3]: no testable cell (testable 0/12, WIN 0)»; secondary E<=1e-2: H-EC3a
testable 6/6, fails 6; H-EC3b refuted; «## EX3 H-EC3y: REFUTED» (testable 3 of 16: comp [2,4,1] theta*, +-0.05).
Report `results-EC3.md`: the verdicts are formal, relative to the frozen set of structures {A, Q, P}.

Not migrated as runnable (historical record): the probe path `ex3_extended.py --probe` and the scripts
`ex3_probe.py`, `ex3_filter_calib.py`, `ex3_families.py`, `ex3_seed_count.py` read / write `raw/probe/`
(EC3x-EXprobe_*, EX3-probe.txt, EX3-filter-calib.txt, ...), which is absent from this repository (a copy is in
Scientific Agents `papers/new-kan2/experiments/raw/probe/`); the prognosis of `experiment-plan-EX-p6.md` and the
calibration line numbers cited there refer to those files. No new hypotheses are introduced by the migration.
