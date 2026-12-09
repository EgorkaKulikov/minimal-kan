"""Edge-wise KAN layer and model on any edge basis (one implementation for all competitors).

    y_q = sum_p sum_i c[q, p, i] B_i(z_p) [+ w_base[q, p] silu(z_p)] [+ bias_q]

Initialisation, base branch and bias are explicit options; ``factories.py`` fixes the standard
configurations used by the experiments.

Initialisation (``init``), all drawn at construction, in this order: coef, w_base, extra:
* "normal":        coef.normal_(0, init_std, generator); w_base.uniform_(+-bound, generator)
                   (also used by ``reset_parameters``);
* "randn":         coef = init_std * randn(n_out, n_in, K); w_base uniform_(+-bound)
                   (global RNG unless a generator is given);
* "randn_per_input": coef[:, p, :] = init_std * randn(n_out, K_p) for p = 0..n_in-1
                   (generator = torch.Generator().manual_seed(seed)).
``base_bound``: "xavier" -> sqrt(6/(n_in + n_out)); "inv_sqrt_in" -> 1/sqrt(n_in).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["EdgeKANLayer", "EdgeKAN", "ModelInfo"]

INITS = ("normal", "randn", "randn_per_input")
BASES = (None, "silu", "silu_clamped")
BASE_BOUNDS = ("xavier", "inv_sqrt_in")


class EdgeKANLayer(nn.Module):
    """Edge-wise layer on a shared basis or on one basis per input (see module docstring).

    basis: one edge basis (shared by all inputs) or a list of n_in bases with equal ``n_basis``
        (per-input domains).
    base: None | "silu" (silu of the raw input) | "silu_clamped" (silu of the input
        clamped to [basis.a, basis.b]).
    input_norm: optional module applied to the input of the basis only (FastKAN LayerNorm).
    """

    def __init__(self, n_in: int, n_out: int, basis, *, init: str = "normal",
                 init_std: float = 0.1, base: Optional[str] = None, base_bound: str = "xavier",
                 bias: bool = False, input_norm: Optional[nn.Module] = None,
                 seed: Optional[int] = None, generator: Optional[torch.Generator] = None,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}, got {init!r}")
        if base not in BASES:
            raise ValueError(f"base must be one of {BASES}, got {base!r}")
        if base_bound not in BASE_BOUNDS:
            raise ValueError(f"base_bound must be one of {BASE_BOUNDS}, got {base_bound!r}")
        self.n_in, self.n_out = int(n_in), int(n_out)
        if isinstance(basis, (list, tuple)):
            if len(basis) != self.n_in:
                raise ValueError("len(basis) != n_in")
            sizes = {int(b.n_basis) for b in basis}
            if len(sizes) != 1:
                raise ValueError("per-input bases must have equal n_basis")
            self.bases = nn.ModuleList(basis)
            self.basis = None
            K = sizes.pop()
        else:
            self.basis = basis
            self.bases = None
            K = int(basis.n_basis)
        self.n_basis = K
        self.init, self.init_std = init, float(init_std)
        self.base, self.base_bound = base, base_bound
        self.coef = nn.Parameter(torch.empty(self.n_out, self.n_in, K, dtype=dtype))
        if base is not None:
            self.w_base = nn.Parameter(torch.empty(self.n_out, self.n_in, dtype=dtype))
        else:
            self.register_parameter("w_base", None)
        self.bias = nn.Parameter(torch.zeros(self.n_out, dtype=dtype)) if bias else None
        self.input_norm = input_norm
        if generator is None and seed is not None:
            generator = torch.Generator().manual_seed(int(seed))
        self._draw(generator)

    # -- initialisation ---------------------------------------------------------------------------
    def _bound(self) -> float:
        if self.base_bound == "xavier":
            return (6.0 / (self.n_in + self.n_out)) ** 0.5
        return 1.0 / math.sqrt(self.n_in)

    def _draw(self, generator: Optional[torch.Generator]) -> None:
        with torch.no_grad():
            if self.init == "normal":
                self.coef.normal_(0.0, self.init_std, generator=generator)
            elif self.init == "randn":
                self.coef.copy_(self.init_std * torch.randn(self.coef.shape, generator=generator,
                                                            dtype=self.coef.dtype))
            else:
                for p in range(self.n_in):
                    self.coef[:, p, :].copy_(self.init_std * torch.randn(
                        self.n_out, self.n_basis, generator=generator, dtype=self.coef.dtype))
            if self.w_base is not None:
                b = self._bound()
                self.w_base.uniform_(-b, b, generator=generator)

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Redraw coef and w_base with the layer's scheme (bias is reset to zero)."""
        self._draw(generator)
        if self.bias is not None:
            with torch.no_grad():
                self.bias.zero_()

    # -- evaluation -------------------------------------------------------------------------------
    def features(self, z: Tensor, deriv: int = 0) -> Tensor:
        """Basis values (..., n_in, n_basis) of the (normalised) input."""
        x = self.input_norm(z) if self.input_norm is not None else z
        if self.basis is not None:
            return self.basis.eval(x, deriv)
        return torch.stack([bs.eval(x[..., p], deriv) for p, bs in enumerate(self.bases)], dim=-2)

    def forward(self, z: Tensor, deriv: int = 0) -> Tensor:
        """z (..., n_in) -> (..., n_out); deriv > 0: derivative of every edge in its own input
        (only without base branch, bias and input normalisation)."""
        if deriv and (self.w_base is not None or self.bias is not None
                      or self.input_norm is not None):
            raise ValueError("deriv > 0 needs a layer without base branch, bias and input_norm")
        out = torch.einsum("...pi,qpi->...q", self.features(z, deriv), self.coef)
        if self.w_base is not None:
            zb = self._clamp_base(z) if self.base == "silu_clamped" else z
            out = out + torch.nn.functional.silu(zb) @ self.w_base.T
        if self.bias is not None:
            out = out + self.bias
        return out

    def edge_functions(self, t: Tensor) -> Tensor:
        """g_{q,p}(t) for 1-D t: (T, n_out, n_in)."""
        if self.basis is not None and self.input_norm is None:
            out = torch.einsum("ti,qpi->tqp", self.basis.eval(t), self.coef)
        else:
            B = self.features(t[:, None].expand(-1, self.n_in))
            out = torch.einsum("tpi,qpi->tqp", B, self.coef)
        if self.w_base is not None:
            if self.base == "silu_clamped" and self.bases is not None:
                tb = self._clamp_base(t[:, None].expand(-1, self.n_in))
                base_values = torch.nn.functional.silu(tb)[:, None, :]
            else:
                tb = t.clamp(min=self._a, max=self._b) if self.base == "silu_clamped" else t
                base_values = torch.nn.functional.silu(tb)[:, None, None]
            out = out + base_values * self.w_base[None, :, :]
        return out

    def _clamp_base(self, z: Tensor) -> Tensor:
        if self.basis is not None:
            return z.clamp(min=self._a, max=self._b)
        return torch.stack([z[..., p].clamp(min=bs.a, max=bs.b)
                            for p, bs in enumerate(self.bases)], dim=-1)

    @property
    def _a(self) -> float:
        return (self.basis if self.basis is not None else self.bases[0]).a

    @property
    def _b(self) -> float:
        return (self.basis if self.basis is not None else self.bases[0]).b

    def n_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    n_trainable = n_params

    def extra_repr(self) -> str:
        return (f"n_in={self.n_in}, n_out={self.n_out}, n_basis={self.n_basis}, init={self.init}, "
                f"base={self.base}, bias={self.bias is not None}")


class ModelInfo:
    """Description object of a model (``family`` and free fields; ``describe()`` for logs)."""

    def __init__(self, family: str, description: str = "", **fields):
        self.family = family
        self._description = description or family
        for k, v in fields.items():
            setattr(self, k, v)

    def describe(self) -> str:
        return self._description


class EdgeKAN(nn.Module):
    """Stack of edge-wise layers."""

    def __init__(self, layers: Sequence[nn.Module], cfg: Optional[ModelInfo] = None,
                 widths: Optional[List[int]] = None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.cfg = cfg
        self.widths = list(widths) if widths is not None else None

    @property
    def depth(self) -> int:
        return len(self.layers)

    def forward(self, x: Tensor) -> Tensor:
        for lay in self.layers:
            x = lay(x)
        return x

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        for lay in self.layers:
            lay.reset_parameters(generator)

    def n_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    n_trainable = n_params

    def n_spline_coefficients(self) -> int:
        return sum(int(lay.coef.numel()) for lay in self.layers)

    def _bases(self) -> List[nn.Module]:
        seen, out = set(), []
        for lay in self.layers:
            for bs in ([lay.basis] if lay.basis is not None else list(lay.bases)):
                if id(bs) not in seen and hasattr(bs, "clip_fraction"):
                    seen.add(id(bs))
                    out.append(bs)
        return out

    def clip_fractions(self) -> Dict[str, float]:
        bases = self._bases()
        if len(bases) == 1 and len(self.layers) > 0 and all(
                lay.basis is bases[0] for lay in self.layers):
            return {"shared": bases[0].clip_fraction()}
        return {f"layer{i}": lay.basis.clip_fraction() for i, lay in enumerate(self.layers)
                if lay.basis is not None}

    def reset_clip_stats(self) -> None:
        for bs in self._bases():
            bs.reset_clip_stats()

    def layer_edge_functions(self, layer: int, t: Tensor) -> Tensor:
        return self.layers[layer].edge_functions(t)

    def extra_repr(self) -> str:
        fam = self.cfg.family if self.cfg is not None else "edge"
        return f"widths={self.widths}, family={fam}, params={self.n_params()}"
