"""Shape parameter of the generating space: bounded reparametrisation and derivatives.

* ``ShapeRange`` / ``BoundedShape`` -- the dimensionless shape lambda*h in (lo, hi) as
  lo + (hi - lo) * sigmoid(theta); theta is the trainable variable, the value never leaves the range.
* ``ReparamTrig`` / ``ReparamHyp`` -- T_gamma and H_{kappa,kappa} with the bounded trainable
  dimensionless shape, evaluated in the well-conditioned local frame (``basis.local_frame_phi``).
  H_{p,q} with p != q has no trainable variant: its space is not shift-invariant, so the
  dimensionless parametrisation through kappa*h is not defined.
* ``dbasis_dshape`` / ``edge_dshape`` -- d omega_j^{(deriv)}(t) / ds and d g^{(deriv)}(t) / ds for
  a trainable shape parameter s of the basis, by forward-mode automatic differentiation of the
  basis evaluation (exact to rounding; agrees with the explicit formula eq:ds-omega, tests/library/fit).
* ``ShapeTrajectory`` -- log of the shape parameter during training.

Default working range (numerical observation, float64, uniform grid on [-1, 1]):
  T_gamma : gamma*h in [1e-2, 3.0]; degenerate at gamma*h = 2*pi*m;
  H_kk    : kappa*h in [1e-2, 3.0].
The upper bound 3.0 < pi keeps the range away from the first degeneracy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
from torch import Tensor
from torch.func import functional_call

from minimal_kan.basis import GeneratingFunction, MinimalSplineBasis, local_frame_phi

__all__ = ["ShapeRange", "BoundedShape", "ReparamTrig", "ReparamHyp", "make_reparam",
           "dbasis_dshape", "edge_dshape", "ShapeTrajectory"]

_DT = torch.float64


@dataclass(frozen=True)
class ShapeRange:
    """Working range (lo, hi) of the dimensionless shape parameter (gamma*h or kappa*h)."""

    lo: float = 1e-2
    hi: float = 3.0

    def __post_init__(self):
        if not (0.0 < self.lo < self.hi):
            raise ValueError(f"0 < lo < hi required, got {self.lo}, {self.hi}")
        if self.hi >= math.pi:
            raise ValueError(f"hi={self.hi} >= pi: the range would include the degenerate "
                             "value gamma*h = pi (see docs/math.md)")


class BoundedShape(nn.Module):
    """Unbounded theta -> value = lo + (hi - lo) * sigmoid(theta) in (lo, hi).

    theta is initialised so that value(theta_0) = init_value.
    """

    def __init__(self, init_value: float, rng: ShapeRange, dtype: torch.dtype = _DT,
                 trainable: bool = True):
        super().__init__()
        self.rng = rng
        if not (rng.lo < init_value < rng.hi):
            raise ValueError(f"initial value {init_value} outside the working range "
                             f"({rng.lo}, {rng.hi})")
        frac = (init_value - rng.lo) / (rng.hi - rng.lo)
        theta0 = torch.log(torch.tensor(frac / (1.0 - frac), dtype=dtype))
        if trainable:
            self.theta = nn.Parameter(theta0)
        else:
            self.register_buffer("theta", theta0)

    def forward(self) -> Tensor:
        """Current dimensionless value (differentiable in theta)."""
        return self.rng.lo + (self.rng.hi - self.rng.lo) * torch.sigmoid(self.theta)

    def edge_proximity(self) -> float:
        """0 at the centre of the range, -> 1 at either bound (sigmoid saturation diagnostic)."""
        v = float(self().detach())
        mid = 0.5 * (self.rng.lo + self.rng.hi)
        half = 0.5 * (self.rng.hi - self.rng.lo)
        return abs(v - mid) / half


class _Reparam(GeneratingFunction):
    """Common code: lambda = value(theta) / h, phi in the local frame (shift-invariant)."""

    shift_invariant = True
    hyp = False
    _name = "gamma"

    def __init__(self, lam_h_init: float, h: float, rng: Optional[ShapeRange] = None,
                 dtype: torch.dtype = _DT, trainable: bool = True):
        super().__init__()
        self.h = float(h)
        self.bounded = BoundedShape(lam_h_init, rng or ShapeRange(), dtype, trainable)

    def _lam(self) -> Tensor:
        return self.bounded() / self.h

    def lam(self) -> Tensor:
        """Current shape parameter lambda = value(theta) / h (differentiable in theta)."""
        return self._lam()

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        return local_frame_phi(self._lam().to(dtype=t.dtype, device=t.device), t, deriv, self.hyp)

    def shape_params(self) -> Dict[str, Tensor]:
        return {self._name: self._lam()}

    def scale(self) -> Optional[Tensor]:
        return self._lam()

    def wronskian_bound(self, lo, hi):
        """W = 1 in the local frame (as for LocalTrig / LocalHyp), independent of lambda*h."""
        return (1, 1.0)


class ReparamTrig(_Reparam):
    """span{1, sin(gamma t), cos(gamma t)} with gamma = value(theta) / h, value = gamma*h in range."""

    family = "T"
    hyp = False
    _name = "gamma"

    @property
    def gamma(self) -> Tensor:
        return self._lam()


class ReparamHyp(_Reparam):
    """span{1, sinh(kappa t), cosh(kappa t)} (H_{kappa,kappa}) with bounded kappa*h."""

    family = "H"
    hyp = True
    _name = "kappa"

    @property
    def kappa(self) -> Tensor:
        return self._lam()

    def shape_params(self) -> Dict[str, Tensor]:
        k = self._lam()
        return {"p": k, "q": k}


def make_reparam(family: str, lam: float, h: float, rng: Optional[ShapeRange] = None,
                 trainable: bool = True) -> _Reparam:
    """Bounded trainable generating space: family 'T' (lam = gamma) or 'H' (lam = kappa = p = q)."""
    if family == "T":
        return ReparamTrig(lam * h, h, rng, trainable=trainable)
    if family == "H":
        return ReparamHyp(lam * h, h, rng, trainable=trainable)
    raise ValueError(f"family {family!r} has no bounded trainable variant (only 'T' and 'H' with "
                     "p = q: the space of H_{p,q}, p != q, is not shift-invariant)")


# ----------------------------------------------------------------------------------------------
#  Derivatives in a shape parameter
# ----------------------------------------------------------------------------------------------

def _param(basis: MinimalSplineBasis, name: str) -> Tuple[str, Tensor]:
    params = dict(basis.named_parameters())
    for key in (name, f"gen.{name}"):
        if key in params:
            return key, params[key]
    raise ValueError(f"no trainable shape parameter {name!r}; trainable parameters of the basis: "
                     f"{sorted(params)} (build the generating space with trainable=True)")


def dbasis_dshape(basis: MinimalSplineBasis, t: Tensor, name: str, deriv: int = 0) -> Tensor:
    """d omega_j^{(deriv)}(t) / ds, shape (..., n_basis), for the trainable shape parameter ``name``.

    ``name`` is the parameter name in the generating space ('gamma', 'kappa', 'p', 'q', 'l1', ...,
    'bounded.theta' for the reparametrised spaces) or its full name in the basis ('gen.gamma').
    Forward-mode AD of the basis evaluation: one evaluation, exact to rounding. Points outside
    [a, b] are clamped as in the basis.
    """
    key, p = _param(basis, name)
    buffers = dict(basis.named_buffers())
    # Inference mode disables forward AD. Re-enable it without changing reverse-mode grad state.
    grad_enabled = torch.is_grad_enabled()
    with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled), fwAD.dual_level():
        # Preserve the trainability flags used to choose e.g. the Hyp evaluation frame.
        params = {k: v.detach().requires_grad_(v.requires_grad) for k, v in basis.named_parameters()}
        params[key] = fwAD.make_dual(params[key], torch.ones_like(p))
        out = functional_call(basis, (params, buffers), (torch.as_tensor(t, dtype=_DT),),
                              {"deriv": deriv})
        tangent = fwAD.unpack_dual(out).tangent
    return tangent if tangent is not None else torch.zeros_like(out)


def edge_dshape(basis: MinimalSplineBasis, coeffs: Tensor, t: Tensor, name: str,
                deriv: int = 0) -> Tensor:
    """d g^{(deriv)}(t) / ds for the edge g = sum_j c_j omega_j; coeffs (n_basis,)."""
    return dbasis_dshape(basis, t, name, deriv) @ torch.as_tensor(coeffs, dtype=_DT)


@dataclass
class ShapeTrajectory:
    """Trajectory of the shape parameter during training.

    steps, values (dimensionless lambda*h), physical (lambda), edge (proximity to the range bound,
    0 centre .. 1 bound), loss.
    """

    steps: List[int] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    physical: List[float] = field(default_factory=list)
    edge: List[float] = field(default_factory=list)
    loss: List[float] = field(default_factory=list)

    def record(self, step: int, value: float, physical: float, edge: float, loss: float) -> None:
        self.steps.append(step)
        self.values.append(value)
        self.physical.append(physical)
        self.edge.append(edge)
        self.loss.append(loss)

    def edge_fraction(self, thr: float = 0.95) -> float:
        """Fraction of steps at the range bound: a large value means the optimum probably lies
        outside the working range, so the result is limited by the reparametrisation."""
        if not self.edge:
            return 0.0
        return sum(1 for e in self.edge if e >= thr) / len(self.edge)

    def final(self) -> Tuple[float, float]:
        """(dimensionless value, physical value) at the last step."""
        return (self.values[-1], self.physical[-1]) if self.values else (float("nan"),) * 2
