# ode-closed-form (former ES3, experiments/kan2)

Protocol: former frozen plan `archive/docs/kan2/plans/experiment-plan-ES3.md` (referenced by the docstring
of `experiments/kan2/scripts/run_es3.py`); report `archive/docs/kan2/reports/results-ES1-ES3.md`.
Design (verbatim from the former scripts): ES3 linear ODEs with closed-form solutions -- (a) -eps^2 u''+u=1 on H(1/eps,1/eps), (b) damped oscillator on ET, (c) u''+(1+t^2)u=f on T3/T1, (d) u''+u=f on T1/T3, vs B, cubic B-splines, Chebyshev; quarter collocation.
Verdict (stored): H-ES3.1: not refuted -- a/H max E 5.34e-14, b/ET 1.55e-14, c/T3 1.87e-14, n(E>=1e-13)=0 (as raw/ES-summary.txt).
No new hypotheses are introduced by the migration.
