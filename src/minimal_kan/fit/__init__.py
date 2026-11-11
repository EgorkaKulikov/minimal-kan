"""minimal_kan.fit: fitting on the minimal-spline basis (no neural-network layers involved).

    lsq     -- direct least squares: lsq_fit_function / lsq_sweep (known function, LsqResult),
               fit_edge (data), solve_linear_ode (collocation), design, evaluate, Reflected, errors
    qi      -- quasi-interpolation operators c = Lambda f(tau): QIOperator, make_qi, qi_fit
    refine  -- exact refinement to a nested grid: refine, refined_basis, is_nested
    shape   -- bounded trainable shape (ShapeRange, BoundedShape, ReparamTrig, ReparamHyp),
               derivatives in the shape parameter (dbasis_dshape, edge_dshape), ShapeTrajectory

Works on ``minimal_kan.basis.MinimalSplineBasis``. Correspondence with the older modules of
``minimal_kan.core`` and ``minimal_kan.kan2``: docs/migration/fit.md.
"""
from .lsq import (LsqResult, Reflected, deriv_error, describe_basis, design, evaluate, fit_edge,
                  lsq_fit_function, lsq_sweep, rel_l2, rel_linf, solve_linear_ode)
from .qi import KINDS, QIOperator, make_qi, qi_fit
from .refine import REFINE_TOL, is_nested, refine, refined_basis
from .shape import (BoundedShape, ReparamHyp, ReparamTrig, ShapeRange, ShapeTrajectory,
                    dbasis_dshape, edge_dshape, make_reparam)

__all__ = [
    "LsqResult", "lsq_fit_function", "lsq_sweep", "describe_basis", "fit_edge", "solve_linear_ode",
    "design", "evaluate", "Reflected", "rel_l2", "rel_linf", "deriv_error",
    "QIOperator", "make_qi", "qi_fit", "KINDS",
    "refine", "refined_basis", "is_nested", "REFINE_TOL",
    "ShapeRange", "BoundedShape", "ReparamTrig", "ReparamHyp", "make_reparam",
    "dbasis_dshape", "edge_dshape", "ShapeTrajectory",
]
