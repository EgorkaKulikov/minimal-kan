"""grant_bench: equal-budget baseline bench for protocol T-ML-10 (grant-kan).

Modules
-------
edges_own : RBF-KAN (FastKAN type), ChebyKAN, Fourier-KAN layers and MLP (float64).
edges_ext : thin wrappers around pykan ``KANLayer`` and efficient-kan ``KANLinear``.
methods   : the 8 methods, their K = 16 selection grids and model builders.
budget    : parameter matching ``match_params`` (tolerance +-5 %).
targets10 : the T-ML-10 targets (classes a, a0, b, c), normalised to sup|f| = 1.
train     : data, the Adam full-batch loop with checkpoints, one job ``run_job``.
stats     : sign test, Holm correction, median CI by order statistics.

Protocol T-ML-12 (parameter efficiency, one-layer additive model, least squares):
edges12    : linear edge feature maps (minimal splines B/T/H/EP/ET, B-splines, Fourier,
             Chebyshev, RBF) and the admissible number of columns K.
targets12  : T-ML-12 targets by name (polynomial ... compositional), sup|f| = 1.
additive12 : f(x) = c0 + sum_i g_i(x_i), LSQ fit (float64), errors, timing.
sweep12    : two-stage space selection by validation, P-sweep, P_eps.

RBF basis and MLP follow ``minimal_kan.kan2`` (competitors.py, competitor_nets.py); they are
copied here so that the bench does not import the year-2 package (exception for
general-purpose baselines, coordination/year2-boundary.md).
"""
