"""Shared numerical blocks of the experiment suites.

A suite imports ``minimal_kan``, the bench core (``minimal_kan_bench``) and ``minimal_kan_bench.common``;
never another suite.  Code used by more than one suite lives here, verbatim (results must not move):

    ode           bases, grids, collocation sets, test grid of the ODE experiments (ES1-ES4, EC1/EC2 targets)
    ode_exact     closed-form ODE solutions (ES1 f1/f2, ES3 a-d)
    shape_search  A-21 shape-parameter search and its log-grid GRID, STLSQ refinement REF
    stlsq         own numpy STLSQ (ES2 baseline, EX2 interpretability)
    pde_problems  model PDEs P1-P4 (ES5; EC2/EC3/EX2 reuse the data constants)
    pde_models    ES5-type networks (A1, A3, KAN-cub, MLP) on minimal_kan.nn / baselines
    pde_train     ES5-type training core (init, Adam + LBFGS) and metrics
"""
