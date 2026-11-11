"""Own float64 implementations of RBF-KAN, ChebyKAN, Fourier-KAN layers and an MLP.

All layers act edge-wise: y_q = sum_p g_{q,p}(x_p) (+ bias for Fourier-KAN).
RBF basis: Gaussian exp(-((t - c_i)/w)^2), as ``kan2.competitors.GaussianRBFBasis``
(FastKAN type). LayerNorm (FastKAN, ``nn.LayerNorm(input_dim)``, affine) is applied to the
input of the RBF expansion only in layers with input_dim > 2: FastKAN forbids it for 1-D
inputs, and for 2-D inputs it maps every point to (+-1, -+1) (protocol T-ML-10-p6, B2).
The base branch acts on the raw input, as in FastKAN.
ChebyKAN: T_k(s) by the three-term recurrence, s = tanh(x)/a or x/a, init std
1/(n_in (deg+1)) as in ChebyKAN (SynodicMonth). Fourier-KAN: cos/sin(k w0 x),
k = 1..G, bias per output, init as FourierKAN (GistNoesis), smooth_init divides
harmonic k by k^2. MLP: copy of ``kan2.competitor_nets.MLP``.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn

DT = torch.float64
_ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}


class EdgeLayer(nn.Module):
    """Generic edge-wise layer on a fixed feature map feats(x) -> (B, n_in, K)."""

    def __init__(self, n_in, n_out, n_feat, coef_std, base=False, bias=False):
        super().__init__()
        self.n_in, self.n_out, self.n_feat = n_in, n_out, n_feat
        self.coef = nn.Parameter(coef_std * torch.randn(n_out, n_in, n_feat, dtype=DT))
        if base:
            bound = 1.0 / math.sqrt(n_in)
            self.w_base = nn.Parameter(torch.empty(n_out, n_in, dtype=DT).uniform_(-bound, bound))
        else:
            self.register_parameter("w_base", None)
        self.bias = nn.Parameter(torch.zeros(n_out, dtype=DT)) if bias else None

    def feats(self, x):  # (B, n_in) -> (B, n_in, K)
        raise NotImplementedError

    def forward(self, x):
        y = torch.einsum("bpk,qpk->bq", self.feats(x), self.coef)
        if self.w_base is not None:
            y = y + torch.nn.functional.silu(x) @ self.w_base.T
        if self.bias is not None:
            y = y + self.bias
        return y


class RBFLayer(EdgeLayer):
    def __init__(self, n_in, n_out, m, width_ratio=1.0, centers=(-2.0, 2.0), base=True,
                 layernorm=None):
        super().__init__(n_in, n_out, m, 0.1, base=base)
        c0, c1 = centers
        self.register_buffer("centers", torch.linspace(c0, c1, m, dtype=DT))
        self.width = width_ratio * (c1 - c0) / (m - 1)
        use_ln = (n_in > 2) if layernorm is None else bool(layernorm)
        if use_ln and n_in <= 2:
            raise ValueError("LayerNorm on inputs of dimension <= 2 is not used (T-ML-10-p6)")
        self.layernorm = nn.LayerNorm(n_in, dtype=DT) if use_ln else None

    def feats(self, x):
        if self.layernorm is not None:
            x = self.layernorm(x)
        r = (x[..., None] - self.centers) / self.width
        return torch.exp(-r * r)


class ChebLayer(EdgeLayer):
    def __init__(self, n_in, n_out, deg, a=1.0, use_tanh=True, init_mult=1.0):
        super().__init__(n_in, n_out, deg + 1, init_mult / (n_in * (deg + 1)))
        self.deg, self.a, self.use_tanh = deg, float(a), bool(use_tanh)

    def feats(self, x):
        s = (torch.tanh(x) if self.use_tanh else x) / self.a
        T = [torch.ones_like(s), s]
        for k in range(1, self.deg):
            T.append(2.0 * s * T[k] - T[k - 1])
        return torch.stack(T[: self.deg + 1], dim=-1)


class FourierLayer(EdgeLayer):
    def __init__(self, n_in, n_out, G, w0=1.0, smooth_init=True):
        super().__init__(n_in, n_out, 2 * G, 1.0, bias=True)
        k = torch.arange(1, G + 1, dtype=DT)
        norm = k ** 2 if smooth_init else torch.full_like(k, math.sqrt(G))
        with torch.no_grad():
            self.coef.copy_(torch.randn(n_out, n_in, 2 * G, dtype=DT)
                            / (math.sqrt(n_in) * torch.cat([norm, norm])))
        self.register_buffer("freq", k * float(w0))

    def feats(self, x):
        z = x[..., None] * self.freq
        return torch.cat([torch.cos(z), torch.sin(z)], dim=-1)


class Stack(nn.Module):
    def __init__(self, layers: List[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for lay in self.layers:
            x = lay(x)
        return x


class MLP(nn.Module):
    """Fully connected net widths = [n_in, w, ..., w, n_out], float64 (kan2 copy)."""

    def __init__(self, widths: List[int], act: str = "silu"):
        super().__init__()
        layers = []
        for i in range(len(widths) - 1):
            layers.append(nn.Linear(widths[i], widths[i + 1], dtype=DT))
            if i < len(widths) - 2:
                layers.append(_ACTS[act]())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def mlp_param_count(n_in: int, n_out: int, depth: int, width: int) -> int:
    w = [n_in] + [width] * depth + [n_out]
    return sum((w[i] + 1) * w[i + 1] for i in range(len(w) - 1))
