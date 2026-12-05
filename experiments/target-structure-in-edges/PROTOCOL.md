# target-structure-in-edges (former EC3 + EC3x + EX3 = EC3y, experiments/kan2)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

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

Hypotheses (in English translation, `experiment-plan-EC-p5.md`):
- **H-EC3a.** sep, sepE, comp, [2,2,1], special δ=±0.05, B second layer: median D over successful seeds ≤1e-2. Not testable with <5 successful out of 10 or if (iii) fails. θ* is an upper bound.
- **H-EC3b.** Same targets, [2,2,1] and [2,4,1], special δ=±0.05 versus B; identical second-layer B and structure sets on both sides; statistic q=D/D_floor(B). A seed with S*=P on either side is "t not tested" and excluded from pairs; its count is reported (A-29 (v)). A cell with median q_B≤2 is the B floor, a control excluded from the hypothesis. Otherwise WIN requires median q_B/median q_spec ≥2 and a one-sided sign test q_spec<q_B over seeds successful on both sides, α=0.05 (not testable with <5 pairs). If (iii) fails, "undetermined". Refuted by one testable cell without WIN.

Secondary threshold E <= 1e-2 for H-EC3a / H-EC3b: declared after the probe (A-31), reported as secondary.

Hypothesis (in English translation, `experiment-plan-EX-p6.md`):
- **H-EC3y** (A-43; sepE, comp; [2,2,1], [2,4,1]; θ*, δ=±0.05; B second layer). A cell is testable with ≥5 successes (E_test≤1e-3, A-46); "supports" means median D^ext ≤θ_D=1e-2, ≤ median D/3, and (iii); "refutes" means median D^ext >θ_D; median D^ext ≤θ_D but > median D/3 is **"undetermined (between thresholds)"** (a). Verdict (b): "supported" if every testable cell supports and there are ≥2; "refuted" if at least one refutes; otherwise "neither supported nor refuted"; untestable cells are listed. (c) "Foreign" functions in (iii), when S* differs over seeds, use the minimum over the S* encountered.

Verdicts (stored, `experiments/kan2/raw/EC3-summary.txt`, `EX-summary.txt`): «H-EC3a [main E<=1e-3]: testable 2/6,
fails 2, holds 0»; «H-EC3b [main E<=1e-3]: no testable cell (testable 0/12, WIN 0)»; secondary E<=1e-2: H-EC3a
testable 6/6, fails 6; H-EC3b refuted; «## EX3 H-EC3y: REFUTED» (testable 3 of 16: comp [2,4,1] theta*, +-0.05).
Report `results-EC3.md`: the verdicts are formal, relative to the frozen set of structures {A, Q, P}.

Not migrated as runnable (historical record): the probe path `ex3_extended.py --probe` and the scripts
`ex3_probe.py`, `ex3_filter_calib.py`, `ex3_families.py`, `ex3_seed_count.py` read / write `raw/probe/`
(EC3x-EXprobe_*, EX3-probe.txt, EX3-filter-calib.txt, ...), which is absent from this repository (a copy is in
Scientific Agents `papers/new-kan2/experiments/raw/probe/`); the prognosis of `experiment-plan-EX-p6.md` and the
calibration line numbers cited there refer to those files. No new hypotheses are introduced by the migration.
