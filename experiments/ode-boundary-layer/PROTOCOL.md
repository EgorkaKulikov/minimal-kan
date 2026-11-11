# ode-boundary-layer (former ES1, experiments/kan2)

Protocol: former frozen plan `archive/docs/kan2/plans/experiment-plan-ES1.md` (referenced by the docstring
of `experiments/kan2/scripts/run_es1.py`); report `archive/docs/kan2/reports/results-ES1-ES3.md`.
Design (verbatim from the former scripts): ES1 boundary layer -eps u'' + u' = f, u(0)=u(1)=0 (f1 = 1, f2 = 1 + cos pi t), collocation on TE(1/eps), EP(1/eps,2/eps), B, cubic B-splines, Chebyshev; grids uniform / Shishkin / geometric(q=0.9); schemes quarter / mid / node04.
Verdict (stored): H-ES1: REFUTED (as stored, tables/ES1-hypothesis.md); A-17 outcomes WIN(B fail) 44, WIN 31, LOSS 2, PARITY 1 (n = 78), as raw/ES-summary-r4.txt.
No new hypotheses are introduced by the migration.
