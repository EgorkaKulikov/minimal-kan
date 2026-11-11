"""Common part of the competing edge bases: domain, input map, clamping, dtype handling.

Contract (shared with ``minimal_kan.basis.MinimalSplineBasis``): attribute ``n_basis`` and
``eval(t, deriv) -> (..., n_basis)``; ``forward(t)`` is ``eval(t, 0)``; ``eval()`` without ``t``
is ``nn.Module.eval()``. Values are computed elementwise, so ``t`` of shape (..., n_in) gives
(..., n_in, n_basis).

Input maps (the former copies used different, numerically non-identical expressions):

* ``"affine"``   s = (2t - a - b)/(b - a)        (former kan2 competitors)
* ``"unit"``     s = 2(t - a)/(b - a) - 1        (former core.competing_bases)
* ``"tanh"``     s = tanh(t)/scale               (former edges_own.ChebLayer, use_tanh=True)
* ``"linear"``   s = t/scale                     (former edges_own.ChebLayer, use_tanh=False)
* ``"identity"`` s = t                           (former edges_own.FourierLayer)

``clamp=True`` clamps t to [a, b] before the map and counts the clamped fraction (former core
behaviour); the former kan2 and grant-bench copies did not clamp.

``cast_input=True`` converts tensor inputs to ``dtype`` (former kan2 behaviour); with ``False``
tensor inputs keep their dtype (former core/grant-bench behaviour, needed for float32 timing
modes). Non-tensor inputs are always converted to ``dtype``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["EdgeBasis", "INPUT_MAPS"]

INPUT_MAPS = ("affine", "unit", "tanh", "linear", "identity")


class EdgeBasis(nn.Module):
    """Base class of the competing edge bases (see module docstring)."""

    def __init__(self, a: float, b: float, *, input_map: str = "affine", scale: float = 1.0,
                 clamp: bool = False, cast_input: bool = False,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        if not b > a:
            raise ValueError("need a < b")
        if input_map not in INPUT_MAPS:
            raise ValueError(f"input_map must be one of {INPUT_MAPS}, got {input_map!r}")
        self.a, self.b, self.dtype = float(a), float(b), dtype
        self.input_map, self.scale = input_map, float(scale)
        self.clamp, self.cast_input = bool(clamp), bool(cast_input)
        # running clamp statistics: plain numbers, not buffers (forward mutates no module state)
        self._clip_count = 0.0
        self._total_count = 0.0

    # -- public -------------------------------------------------------------------------------
    def eval(self, t=None, deriv: int = 0):
        if t is None:
            return super().eval()
        if deriv not in (0, 1, 2):
            raise ValueError("deriv must be 0, 1 or 2")
        if not torch.is_tensor(t) or self.cast_input:
            t = torch.as_tensor(t, dtype=self.dtype)
        if self.clamp:
            t = self._clip(t)
        return self._eval(t, deriv)

    def forward(self, t, deriv: int = 0):
        return self.eval(t, deriv)

    def clip_fraction(self) -> float:
        return self._clip_count / self._total_count if self._total_count > 0 else 0.0

    def reset_clip_stats(self) -> None:
        self._clip_count = 0.0
        self._total_count = 0.0

    def extra_repr(self) -> str:
        return f"n_basis={self.n_basis}, [{self.a:g},{self.b:g}], map={self.input_map}"

    # -- helpers ------------------------------------------------------------------------------
    def _clip(self, t: Tensor) -> Tensor:
        with torch.no_grad():
            self._clip_count += float(((t < self.a) | (t > self.b)).sum())
            self._total_count += float(t.numel())
        return t.clamp(min=self.a, max=self.b)

    def _map(self, t: Tensor):
        """s and ds/dt (None if unavailable); expressions exactly as in the former copies."""
        m = self.input_map
        if m == "affine":
            L = self.b - self.a
            return (2.0 * t - self.a - self.b) / L, 2.0 / L
        if m == "unit":
            return 2.0 * (t - self.a) / (self.b - self.a) - 1.0, 2.0 / (self.b - self.a)
        if m == "tanh":
            return torch.tanh(t) / self.scale, None
        if m == "linear":
            return t / self.scale, 1.0 / self.scale
        return t, 1.0

    def _chain(self, out: Tensor, c, d: int) -> Tensor:
        if d == 0:
            return out
        if c is None:
            raise ValueError(f"derivatives are not available for input_map={self.input_map!r}")
        return out * c ** d

    def _eval(self, t: Tensor, d: int) -> Tensor:
        raise NotImplementedError
