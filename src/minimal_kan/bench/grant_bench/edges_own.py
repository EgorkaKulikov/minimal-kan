"""Former own float64 RBF-KAN, ChebyKAN, Fourier-KAN layers and MLP of the bench -- thin
wrappers over ``minimal_kan.baselines`` (deprecated; docs/migration/baselines.md).

Same constructors, defaults and random draws as before: RBF (FastKAN type, LayerNorm on the basis
input only for n_in > 2, base silu of the raw input, bound 1/sqrt(n_in)), ChebyKAN (s = tanh(x)/a
or x/a, recurrence, init 1/(n_in (deg+1))), Fourier-KAN (cos/sin(k w0 x), bias, FourierKAN init),
MLP (default act 'silu'). ``feats(x)`` and the former attribute ``layernorm`` are kept.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from minimal_kan.baselines import factories as _F
from minimal_kan.baselines import layers as _L
from minimal_kan.baselines import mlp as _M
from minimal_kan.baselines.mlp import mlp_param_count

__all__ = ["EdgeLayer", "RBFLayer", "ChebLayer", "FourierLayer", "Stack", "MLP", "mlp_param_count",
           "DT"]

DT = torch.float64

class EdgeLayer(_L.EdgeKANLayer):
    """``baselines.EdgeKANLayer`` with the former attribute names ``feats`` and ``layernorm``."""

    def feats(self, x):
        """Basis values (B, n_in, K) of the (normalised) input."""
        return self.features(x)

    @property
    def layernorm(self):
        return self.input_norm


def _legacy(layer: _L.EdgeKANLayer) -> EdgeLayer:
    layer.__class__ = EdgeLayer          # same state; adds the former attribute names only
    return layer


def RBFLayer(n_in, n_out, m, width_ratio=1.0, centers=(-2.0, 2.0), base=True, layernorm=None):
    """Former RBFLayer (FastKAN type)."""
    return _legacy(_F.rbf_layer(n_in, n_out, m, width_ratio, centers, base, layernorm))


def ChebLayer(n_in, n_out, deg, a=1.0, use_tanh=True, init_mult=1.0):
    """Former ChebLayer (ChebyKAN)."""
    return _legacy(_F.cheb_layer(n_in, n_out, deg, a, use_tanh, init_mult))


def FourierLayer(n_in, n_out, G, w0=1.0, smooth_init=True):
    """Former FourierLayer (FourierKAN, GistNoesis)."""
    return _legacy(_F.fourier_layer(n_in, n_out, G, w0, smooth_init))


class Stack(_L.EdgeKAN):
    def __init__(self, layers: List[nn.Module]):
        super().__init__(layers)


class MLP(_M.MLP):
    """Fully connected net widths = [n_in, w, ..., w, n_out], float64 (default act 'silu')."""

    def __init__(self, widths: List[int], act: str = "silu"):
        super().__init__(widths, act)

