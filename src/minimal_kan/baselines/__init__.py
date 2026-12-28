"""Competing KAN parametrisations and the MLP baseline -- one implementation per family.

Edge bases share the contract of ``minimal_kan.basis.MinimalSplineBasis`` (``n_basis``,
``eval(t, deriv)``). ``EdgeKANLayer``/``EdgeKAN`` build networks on any of them; the functions in
``factories`` build the standard configurations of each competitor (docs/api.md). Wrappers of the
external libraries (pykan, efficient-kan) import them lazily and require separate installation.
"""
from ._edge import INPUT_MAPS, EdgeBasis
from ._local_fused import local_fused
from .bspline import BSplineBasis, SparseBSplineLayer, bspline_sparse
from .external import EffKANNet, PykanNet
from .factories import (STRUCTURED_KINDS, basis_kan_layer, bspline_kan, bspline_kan_layer,
                        cheb_layer, cheb_vec_layer, equalize_budget, fourier_layer, kan2_chebyshev,
                        kan2_cubic_bspline, kan2_fourier, kan2_rbf, rbf_layer, structured_basis,
                        structured_kan, structured_kan_layer)
from .global_bases import ChebyshevBasis, FourierBasis, GaussianRBFBasis, SineBasis
from .layers import EdgeKAN, EdgeKANLayer, ModelInfo
from .mlp import ACTIVATIONS, MLP, mlp_param_count, mlp_width_for_budget

__all__ = [
    "EdgeBasis", "INPUT_MAPS", "ChebyshevBasis", "FourierBasis", "SineBasis", "GaussianRBFBasis",
    "BSplineBasis", "bspline_sparse", "SparseBSplineLayer", "EdgeKANLayer", "EdgeKAN",
    "ModelInfo", "MLP", "ACTIVATIONS", "mlp_param_count", "mlp_width_for_budget", "PykanNet",
    "EffKANNet", "STRUCTURED_KINDS", "structured_basis", "structured_kan_layer", "structured_kan",
    "equalize_budget", "bspline_kan_layer", "bspline_kan", "rbf_layer", "cheb_layer",
    "cheb_vec_layer", "fourier_layer", "basis_kan_layer", "kan2_chebyshev", "kan2_fourier",
    "kan2_rbf", "kan2_cubic_bspline", "local_fused",
]
