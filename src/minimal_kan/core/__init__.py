"""Deprecated: use minimal_kan.basis / nn / fit / baselines in new code (docs/architecture-migration.md).

minimal_kan.core: minimal-spline basis, KAN layer/model, least squares, training.

Public API (see docs/api.md)::

    from minimal_kan.core import BasisConfig, MinimalSplineBasis, MinimalSplineKAN, KANLinear
"""
from minimal_kan.core.minimal_spline_basis import (BasisConfig, GeneratingFunction,
                                                   HyperbolicGenerating, MinimalSplineBasis,
                                                   PolynomialGenerating, TrigonometricGenerating,
                                                   make_generating)
from minimal_kan.core.generating_local import (LocalHypGenerating, LocalTrigGenerating,
                                               make_generating_stable)
from minimal_kan.core.gate import GateRejected, GateReport, run_gate
from minimal_kan.core.kan_layer import MinimalSplineKANLayer
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.kan_linear import KANLinear
from minimal_kan.core.lsq_fit import LsqResult, lsq_fit_edge, lsq_sweep
from minimal_kan.core.init_schemes import InitConfig

__all__ = [
    "BasisConfig", "MinimalSplineBasis", "GeneratingFunction",
    "PolynomialGenerating", "TrigonometricGenerating", "HyperbolicGenerating",
    "LocalTrigGenerating", "LocalHypGenerating", "make_generating", "make_generating_stable",
    "run_gate", "GateReport", "GateRejected",
    "MinimalSplineKANLayer", "MinimalSplineKAN", "KANLinear", "InitConfig",
    "lsq_fit_edge", "lsq_sweep", "LsqResult",
]
