"""Former kan2 competing edge bases -- thin wrappers over ``minimal_kan.baselines`` (deprecated).

Same signatures and values as before (docs/migration/baselines.md): input map
s = (2t - a - b)/(b - a), no clamping, float64. Use ``minimal_kan.baselines`` directly in new code.
"""
from __future__ import annotations

import torch

from minimal_kan.baselines import bspline as _bs
from minimal_kan.baselines import global_bases as _gb

__all__ = ["CubicBSplineBasis", "ChebyshevBasis", "FourierBasis",
           "GaussianRBFBasis", "BasisKANLayer", "MLP", "mlp_width_for_budget",
           "mlp_param_count"]

_DT = torch.float64


class CubicBSplineBasis(_bs.BSplineBasis):
    """Cubic B-splines on a uniform grid of n intervals, n + 3 functions (cardinal form)."""

    def __init__(self, n: int, a: float = 0.0, b: float = 1.0):
        super().__init__(n, 3, a, b, method="cardinal", cast_input=True, dtype=_DT)
        self.n = int(n)


class ChebyshevBasis(_gb.ChebyshevBasis):
    """T_0..T_deg of s = (2t - a - b)/(b - a), no clamping; n_basis = deg + 1."""

    def __init__(self, deg: int, a: float = -1.0, b: float = 1.0):
        super().__init__(deg, a, b, input_map="affine", cast_input=True, dtype=_DT)


class FourierBasis(_gb.FourierBasis):
    """(1, cos(k pi s), sin(k pi s)), k = 1..K; n_basis = 2K + 1."""

    def __init__(self, K: int, a: float = -1.0, b: float = 1.0):
        super().__init__(K, a, b, input_map="affine", constant=True, order="cos_sin",
                         cast_input=True, dtype=_DT)


class GaussianRBFBasis(_gb.GaussianRBFBasis):
    """m Gaussians exp(-((t - c_i)/w)^2), centres uniform on [a, b], w = (b - a)/(m - 1)."""

    def __init__(self, m: int, a: float = -1.0, b: float = 1.0, width=None):
        super().__init__(m, a, b, width, cast_input=True, dtype=_DT)


from .competitor_nets import BasisKANLayer, MLP, mlp_param_count, mlp_width_for_budget  # noqa: E402
