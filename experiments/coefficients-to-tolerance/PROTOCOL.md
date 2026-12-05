# coefficients-to-tolerance (former EC1, experiments/kan2)

> Translation note: English translation of the original protocol passages and quotations. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.

Protocol: former frozen plan `archive/docs/kan2/plans/experiment-plan-EC.md` §1 (EC1) with part 4
`experiment-plan-EC-p4.md` §5–§7 and amendments A-10, A-15, A-28, A-29, A-30, M1-r4, m2-r3, m3-r3; report
`archive/docs/kan2/reports/results-EC1.md` (+ `-p2.md`). The archive is removed in phase 5; what the analysis
needs from it is copied here (`analysis.yaml: forecast_p4`, the p4 §6 forecast table).

Design (plan §1, quoted in short): targets ES1 f2 ε∈{1e-2,1e-3}; ES2 ET(0.5,3), ET(1,5), EP(2,7), TE(20);
ES3 (b) in all branches, (a) ε=1e-2, (c), (d) only θ* and δ=±0.05 (A-28 (b)). Parametrizations: B; CB3; CHEB;
RBF; FOURIER (control); special φ_θ: oracle θ*, detuned θ*(1+δ), δ=±0.05, θ̂ from the same data (control on
ET/EP/TE, A-29 (a)), θ̂ₙ from noisy data σ=0.01, data seeds 1…5, one A-21 search per seed at n=4 (A-30), on
ET(1,5), EP(2,7), TE(20). N_par: 16 geometric levels 4…256 (+ aux 64, 128 for C, p). Fit `lsq.fit_edge` on
the ES1 fit grid (cell midpoints, 1024 + 512 per layer), errors E, E_d1, E_d2 on the ES1 test grid.
N_tol(τ): ml-16 with the A-28 (a) `ill_cond` exception (strict N_tol alongside); τ∈{1e-2,1e-4,1e-6,1e-8}
for E, τ'∈{1e-1,…,1e-6} for E_d1, E_d2. Boundary H-EC1 cells (ratio in [1.5, 2.5]) refined by dense n (A-29 (d)).
Censoring: WIN only if 2N_s ≤ N_max and X unreached or N_x ≥ 2N_s; outcomes PARITY/LOSS by A-4.

Hypothesis (English translation, plan §1):
> **H-EC1.** On ES1 f2 and ES2, τ∈{1e-4,1e-6}, in cells not excluded by `forced_unreached` (the rule above,
> including ceiling A-29 (b)): special δ=±0.05, θ̂ on f2 and θ̂ₙ on ET(1,5), EP(2,7), TE(20) versus X∈{B, RBF} gives WIN
> under the censoring rule. Refuted by one cell (variant, X) with PARITY/LOSS; "not comparable" neither supports nor
> refutes it. An `ill_cond` flag on one side: the outcome is reported alongside the flag; the cell is excluded only if
> the strict and A-28 outcomes differ (m2-r3). Pre-run forecast (A-29 (d)): expected
> refutation -- ET(0.5,3), τ=1e-4, δ=±0.05 versus B, 48/27=1.78 on the scan levels ⇒ PARITY; the outcome is determined by
> dense n (p4 §6). No forecast versus CB3, CHEB; A-4 outcomes are reported. N_tol forecast -- p4 §6.

Verdict (stored, `experiments/kan2/raw/EC1-summary.txt`): «H-EC1 cells 68 {'WIN': 22, 'not_comparable': 8,
'ceiling': 32, 'both_fu': 4, 'A-4': 2}»; «H-EC1 verdict: REFUTED, 2 cell(s): ET:0.5,3 spec+0.05 vs B E@0.0001;
EP:2,7 spec_hat_n vs B E@0.0001». The report calls the first cell fragile: "determined by exceeding τ by 1.5 % at
N=22" (E(22) = 1.0146e-4 > τ = 1e-4; at N_s = 22 the outcome would be WIN, 45 ≥ 44).

Forecast (p4 §6): produced before the freeze by `ec1_forecast.py` from the probe `raw/probe/EC1-probe.json`
(+ `EC1-probe-A30.json`); the probe raw is not in the repository, so the forecast is a **historical record, not
recomputed**; it enters the summary only as the frozen table (`forecast_p4`), compared with the fact as before.

Mapping: method `ec1:<par>` × target `ec1:<target>` = one pair of the former run (90 pairs); one record per pair
(step 0) holds the level records and the dense-n records. Manuscript: new-kan2 `sec8-comparison.tex`
section "Special generating functions and known parametrizations", `tab:C-params` (B half; the RBF half is EX1),
`tab:A-runs` "32 comparisons, 293 s". No new hypotheses are introduced by the migration.
