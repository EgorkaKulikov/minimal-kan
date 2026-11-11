"""Deprecated: use minimal_kan.basis / nn / fit / baselines in new code (docs/architecture-migration.md).

kan2: quadratic minimal splines with an arbitrary generating function on KAN edges.

Generating functions phi = (1, rho, sigma) with a Wronskian check (``generating``,
``families``, ``wronskian``); non-uniform grids including Shishkin and geometric
(``grids``); the spline basis with numerically stable formulas at large lambda*h
(``basis``) and an mpmath reference (``reference_mp``); quasi-interpolation operators
c = Lambda v (``qi``); KAN layers parametrised by coefficients or nodal values
(``layers``); competing edge bases and direct least squares for edges and linear ODEs
(``competitors``, ``competitor_nets``, ``lsq``).

Modules import each other relatively; after ``pip install -e .`` use, for example,
``from minimal_kan.kan2 import MinimalSplineBasis, Trig, KAN2``.
"""
from minimal_kan.basis.generating import GeneratingFunction, Poly, Trig, Custom, Hyp, ExpPair, TExp, ExpTrig
from minimal_kan.basis.spline import MinimalSplineBasis
from .qi import QIOperator, make_qi
from .edge_spec import EdgeSpec
from .layers import KANLayer2, KAN2
from .competitors import CubicBSplineBasis, ChebyshevBasis, FourierBasis, GaussianRBFBasis
from .competitor_nets import BasisKANLayer, MLP
from .lsq import fit_edge, solve_linear_ode, evaluate
from . import grids, wronskian, reference_mp  # aliases of minimal_kan.basis.{grid,checks,reference}

__all__ = [
    "GeneratingFunction", "Poly", "Trig", "Custom",
    "Hyp", "ExpPair", "TExp", "ExpTrig",
    "MinimalSplineBasis", "QIOperator", "make_qi",
    "EdgeSpec", "KANLayer2", "KAN2",
    "CubicBSplineBasis", "ChebyshevBasis", "FourierBasis", "GaussianRBFBasis",
    "BasisKANLayer", "MLP", "fit_edge", "solve_linear_ode", "evaluate",
    "grids", "wronskian", "reference_mp",
]
