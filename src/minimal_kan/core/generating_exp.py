#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exponential generating functions EP and ET for the main package.

EP : V = span{1, e^{l1 t}, e^{l2 t}},                      l1 != l2 real, nonzero.
ET : V = span{1, e^{-mu t} cos(gamma t), e^{-mu t} sin(gamma t)},     gamma > 0.

Both spaces are shift-invariant (roots {0, l1, l2} and {0, -mu +- i gamma}),
so the basis is computed in the local coordinate of each interval
(cfg.shift=True is required), as for B, T and H_{k,k}.

Conditioning. The basis depends on phi only through V = span{1, rho, sigma}.
Near u = 0 the raw columns (1, e^{l1 u}, e^{l2 u}) are almost collinear and
the cross products d_j lose accuracy (observed 3e-12 already at n = 32,
paper M numerics, README note 2). We therefore use a local basis of the
same space built by divided differences:

  EP: f1(u) = expm1(l1 u)/l1                                  ~ u
      f2(u) = (expm1(l2 u)/l2 - expm1(l1 u)/l1)/(l2 - l1)     ~ u^2/2
  ET: rho(u)   = e^{-mu u} cos(gamma u) - 1   (expm1 form, no cancellation)
      sigma(u) = e^{-mu u} sin(gamma u)

`dphi_ds(t, deriv, name)` returns the derivative of this parametrisation with
respect to a shape parameter; it is the input d_s phi of eq:ds-omega
(paper M, P5), valid for any smooth parametrisation of V_s (S1, S2).

TE = (1, t, e^{-l t}) is deliberately NOT provided (year-2 object).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.core.minimal_spline_basis import GeneratingFunction

__all__ = ["ExponentialGenerating", "DampedTrigGenerating"]


def _param(module: nn.Module, name: str, val: float, dtype, trainable: bool) -> None:
    v = torch.as_tensor(float(val), dtype=dtype)
    if trainable:
        module.register_parameter(name, nn.Parameter(v))
    else:
        module.register_buffer(name, v)


class ExponentialGenerating(GeneratingFunction):
    """EP: phi = (1, f1, f2) spanning {1, e^{l1 t}, e^{l2 t}}; W != 0 everywhere."""

    family = "EP"
    shift_invariant = True

    def __init__(self, l1: float, l2: float, dtype: torch.dtype = torch.float64,
                 trainable: bool = False):
        super().__init__()
        if l1 == 0 or l2 == 0 or l1 == l2:
            raise ValueError(f"EP requires l1 != l2, both nonzero; got {l1}, {l2}")
        _param(self, "l1", l1, dtype, trainable)
        _param(self, "l2", l2, dtype, trainable)

    def _lam(self, t: Tensor):
        return (self.l1.to(dtype=t.dtype, device=t.device),
                self.l2.to(dtype=t.dtype, device=t.device))

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        l1, l2 = self._lam(t)
        dl = l2 - l1
        z = torch.zeros_like(t)
        if deriv == 0:
            g1, g2 = torch.expm1(l1 * t) / l1, torch.expm1(l2 * t) / l2
            return torch.stack([torch.ones_like(t), g1, (g2 - g1) / dl], dim=-1)
        e1, e2 = torch.exp(l1 * t), torch.exp(l2 * t)
        if deriv == 1:
            return torch.stack([z, e1, (e2 - e1) / dl], dim=-1)
        if deriv == 2:
            return torch.stack([z, l1 * e1, (l2 * e2 - l1 * e1) / dl], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def dphi_ds(self, t: Tensor, deriv: int, name: str) -> Tensor:
        """d/ds of phi^{(deriv)}(t), s in {'l1', 'l2'}, deriv in {0, 1}."""
        l1, l2 = self._lam(t)
        dl = l2 - l1
        z = torch.zeros_like(t)
        e1, e2 = torch.exp(l1 * t), torch.exp(l2 * t)
        if deriv == 0:
            g1, g2 = torch.expm1(l1 * t) / l1, torch.expm1(l2 * t) / l2
            f2 = (g2 - g1) / dl
            if name == "l1":
                dg1 = (t * e1 - g1) / l1
                return torch.stack([z, dg1, (f2 - dg1) / dl], dim=-1)
            if name == "l2":
                dg2 = (t * e2 - g2) / l2
                return torch.stack([z, z, (dg2 - f2) / dl], dim=-1)
        elif deriv == 1:
            f2p = (e2 - e1) / dl
            if name == "l1":
                return torch.stack([z, t * e1, (f2p - t * e1) / dl], dim=-1)
            if name == "l2":
                return torch.stack([z, z, (t * e2 - f2p) / dl], dim=-1)
        raise ValueError(f"EP: unsupported (deriv={deriv}, name={name!r})")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"l1": self.l1, "l2": self.l2}


class DampedTrigGenerating(GeneratingFunction):
    """ET: phi = (1, e^{-mu t}cos(gamma t) - 1, e^{-mu t} sin(gamma t)), gamma > 0."""

    family = "ET"
    shift_invariant = True

    def __init__(self, mu: float, gamma: float, dtype: torch.dtype = torch.float64,
                 trainable: bool = False):
        super().__init__()
        if not gamma > 0:
            raise ValueError(f"ET requires gamma > 0, got {gamma}")
        _param(self, "mu", mu, dtype, trainable)
        _param(self, "gamma", gamma, dtype, trainable)

    def _prm(self, t: Tensor):
        mu = self.mu.to(dtype=t.dtype, device=t.device)
        g = self.gamma.to(dtype=t.dtype, device=t.device)
        return mu, g, torch.exp(-mu * t), torch.cos(g * t), torch.sin(g * t)

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        mu, g, e, c, s = self._prm(t)
        z = torch.zeros_like(t)
        if deriv == 0:
            rho = torch.expm1(-mu * t) * c - 2.0 * torch.sin(0.5 * g * t) ** 2
            return torch.stack([torch.ones_like(t), rho, e * s], dim=-1)
        if deriv == 1:
            return torch.stack([z, e * (-mu * c - g * s), e * (-mu * s + g * c)], dim=-1)
        if deriv == 2:
            a, b = mu * mu - g * g, 2.0 * mu * g
            return torch.stack([z, e * (a * c + b * s), e * (a * s - b * c)], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def dphi_ds(self, t: Tensor, deriv: int, name: str) -> Tensor:
        """d/ds of phi^{(deriv)}(t), s in {'mu', 'gamma'}, deriv in {0, 1}."""
        mu, g, e, c, s = self._prm(t)
        z = torch.zeros_like(t)
        if deriv == 0:
            if name == "mu":
                return torch.stack([z, -t * e * c, -t * e * s], dim=-1)
            if name == "gamma":
                return torch.stack([z, -t * e * s, t * e * c], dim=-1)
        elif deriv == 1:
            if name == "mu":
                return torch.stack([z, e * (t * (mu * c + g * s) - c),
                                    e * (t * (mu * s - g * c) - s)], dim=-1)
            if name == "gamma":
                return torch.stack([z, e * (mu * t * s - s - g * t * c),
                                    e * (-mu * t * c + c - g * t * s)], dim=-1)
        raise ValueError(f"ET: unsupported (deriv={deriv}, name={name!r})")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"mu": self.mu, "gamma": self.gamma}
