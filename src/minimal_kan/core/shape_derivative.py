#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Explicit derivative of the basis with respect to a shape parameter.

Implements eq:ds-omega of paper M (proof P5, status proven):

    d_s omega_j^{(i)}(t) = l_j^k( d_s phi^{(i)}(t) - sum_{m=k-2}^{k} omega_m^{(i)}(t) d_s a_m^N ),
    d_s a_m^N = b_m - [ (d_s d_{m+2})^T a_m^N + d_{m+2}^T b_m ] / (d_{m+2}^T phi'_{m+1}) * phi'_{m+1},
    b_m = d_s phi_{m+1} - alpha_{m+1} d_s phi'_{m+1},
    d_s d_j = d_s phi_j x phi'_j + phi_j x d_s phi'_j,

for t in the interval k, j in {k-2, k-1, k}; l_j^k are the rows of A_k^{-1},
written explicitly exactly as in `MinimalSplineBasis._build_cache` (the same
d_j, so that l_j^k(phi) reproduces the basis values bit-for-bit in structure).
Hypotheses: (S1) smoothness of phi, d_t phi, d_s phi, d_s d_t phi; (S2) the
chain exists and is complete at the current s. The grid does not depend on s.

The formula is evaluated in the same local frame as the basis (shift=True for
shift-invariant spaces): the frame origin c_k does not depend on s, so
phi(t - c_k; s) is a smooth parametrisation of V_s on each interval.

H_{p,q}: with shift=True (p = q) only the joint parameter 'kappa' (p = q = kappa)
keeps V_s shift-invariant; 'p' / 'q' separately are accepted only with
shift=False. Autograd remains available as an independent check.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis

__all__ = ["dphi_ds", "dbasis_dshape", "dbasis_dshape_sparse", "edge_dshape"]

_NAMES = {"B": (), "T": ("gamma",), "H": ("kappa", "p", "q"),
          "EP": ("l1", "l2"), "ET": ("mu", "gamma")}


def dphi_ds(gen, t: Tensor, deriv: int, name: str) -> Tensor:
    """d/ds of phi^{(deriv)}(t) for the shape parameter `name`; deriv in {0, 1}."""
    if hasattr(gen, "dphi_ds"):
        return gen.dphi_ds(t, deriv, name)
    z = torch.zeros_like(t)
    fam = gen.family
    if fam == "T" and name == "gamma":
        g = gen.gamma.to(dtype=t.dtype, device=t.device)
        c, s = torch.cos(g * t), torch.sin(g * t)
        if deriv == 0:
            return torch.stack([z, t * c, -t * s], dim=-1)
        if deriv == 1:
            return torch.stack([z, c - g * t * s, -s - g * t * c], dim=-1)
    if fam == "H" and name in ("p", "q", "kappa"):
        p = gen.p.to(dtype=t.dtype, device=t.device)
        q = gen.q.to(dtype=t.dtype, device=t.device)
        if deriv == 0:
            dp = torch.stack([z, t * torch.cosh(p * t), z], dim=-1)
            dq = torch.stack([z, z, t * torch.sinh(q * t)], dim=-1)
        elif deriv == 1:
            dp = torch.stack([z, torch.cosh(p * t) + p * t * torch.sinh(p * t), z], dim=-1)
            dq = torch.stack([z, z, torch.sinh(q * t) + q * t * torch.cosh(q * t)], dim=-1)
        else:
            raise ValueError(f"deriv must be 0 or 1, got {deriv}")
        return {"p": dp, "q": dq, "kappa": dp + dq}[name]
    raise ValueError(f"no shape parameter {name!r} for family {fam!r} (deriv={deriv})")


def _check_name(basis: MinimalSplineBasis, name: str) -> None:
    cfg = basis.cfg
    if name not in _NAMES.get(cfg.family, ()):
        raise ValueError(f"family {cfg.family!r} has shape parameters {_NAMES.get(cfg.family)}, "
                         f"got {name!r}")
    if cfg.family == "H" and cfg.shift and name != "kappa":
        raise ValueError("H with shift=True (p = q): only the joint parameter 'kappa' keeps the "
                         "space shift-invariant; use name='kappa'")


def _interval_quantities(basis: MinimalSplineBasis, k: Tensor, name: str):
    """Per-point chain, its s-derivative and the explicit rows l^k (local frame)."""
    cfg, gen, x = basis.cfg, basis.gen, basis.x
    c = x[k + 2] if cfg.shift else torch.zeros_like(x[k + 2])
    offs = torch.arange(-1, 3, device=x.device)
    u = x[(k[..., None] + offs) + 2] - c[..., None]            # (...,4): x_{k-1..k+2}
    P, Q = gen.phi(u, 0), gen.phi(u, 1)
    dP, dQ = dphi_ds(gen, u, 0, name), dphi_ds(gen, u, 1, name)
    D = torch.cross(P, Q, dim=-1)
    dD = torch.cross(dP, Q, dim=-1) + torch.cross(P, dQ, dim=-1)
    Pm, Qm, dPm, dQm = P[..., 0:3, :], Q[..., 0:3, :], dP[..., 0:3, :], dQ[..., 0:3, :]
    Dm, dDm = D[..., 1:4, :], dD[..., 1:4, :]
    den = (Dm * Qm).sum(-1)
    alpha = (Dm * Pm).sum(-1) / den
    A = Pm - alpha[..., None] * Qm                               # a^N_{k-2}, a^N_{k-1}, a^N_k
    b = dPm - alpha[..., None] * dQm
    dalpha = ((dDm * A).sum(-1) + (Dm * b).sum(-1)) / den
    dA = b - dalpha[..., None] * Qm
    return c, D[..., 0, :], D[..., 1, :], D[..., 2, :], A, dA


def _rows(Dm1, D0, Dp1, A, X):
    """(l_{k-2}(X), l_{k-1}(X), l_k(X)) for vectors X (..., 3) — rows of A_k^{-1}."""
    lk = (D0 * X).sum(-1) / (D0 * A[..., 2, :]).sum(-1)
    lkm1 = ((Dm1 * X).sum(-1) - (Dm1 * A[..., 2, :]).sum(-1) * lk) / (Dm1 * A[..., 1, :]).sum(-1)
    lkm2 = (Dp1 * X).sum(-1) / (Dp1 * A[..., 0, :]).sum(-1)
    return torch.stack([lkm2, lkm1, lk], dim=-1)


def dbasis_dshape_sparse(basis: MinimalSplineBasis, t: Tensor, name: str, deriv: int = 0,
                         force_k: Optional[Tensor] = None):
    """Sparse d_s omega_j^{(deriv)}(t): (vals, idx), both (..., 3), idx = j + 2 = (k, k+1, k+2).

    Points outside [a, b] are clipped (as in the basis) and get the boundary value.
    """
    if deriv not in (0, 1):
        raise ValueError(f"deriv must be 0 or 1, got {deriv}")
    _check_name(basis, name)
    cfg = basis.cfg
    with torch.no_grad():
        tc = t.clamp(min=cfg.a, max=cfg.b)
        if force_k is None:
            k = torch.floor((tc - cfg.a) / cfg.h).to(torch.long).clamp_(0, cfg.n - 1)
        else:
            k = force_k.to(torch.long).clamp(0, cfg.n - 1)
    c, Dm1, D0, Dp1, A, dA = _interval_quantities(basis, k, name)
    u = tc - c
    F = basis.gen.phi(u, deriv)
    om = _rows(Dm1, D0, Dp1, A, F)                               # omega_{k-2..k}^{(deriv)}(t)
    rhs = dphi_ds(basis.gen, u, deriv, name) - (om[..., None] * dA).sum(-2)
    vals = _rows(Dm1, D0, Dp1, A, rhs)
    idx = torch.stack([k, k + 1, k + 2], dim=-1)
    return vals, idx


def dbasis_dshape(basis: MinimalSplineBasis, t: Tensor, name: str, deriv: int = 0) -> Tensor:
    """Dense d_s omega_j^{(deriv)}(t), shape (..., n+2), by eq:ds-omega (paper M)."""
    vals, idx = dbasis_dshape_sparse(basis, t, name, deriv)
    out = torch.zeros(*t.shape, basis.cfg.n_basis, dtype=vals.dtype, device=vals.device)
    return out.scatter(-1, idx, vals)


def edge_dshape(basis: MinimalSplineBasis, coeffs: Tensor, t: Tensor, name: str,
                deriv: int = 0) -> Tensor:
    """d_s g^{(deriv)}(t) for an edge g = sum_j c_j omega_j; coeffs shape (n+2,). Cost O(1)/point."""
    vals, idx = dbasis_dshape_sparse(basis, t, name, deriv)
    return (vals * coeffs.to(vals.dtype)[idx]).sum(-1)
