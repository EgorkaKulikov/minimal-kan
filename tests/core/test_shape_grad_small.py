#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Autograd derivative of the basis in the shape parameter at small lambda*h (T_gamma, H_{kappa,kappa}).

The classical frames (1, sin, cos) / (1, sinh, cosh) give d omega / d lambda with relative error
~eps/(lambda h)^3 (4e-6 at 1e-2, 4e-2 at 1e-3). The default frames of make_generating and the bounded
reparametrisation of shape_estimation must stay accurate:
  * torch.autograd.gradcheck in float64 at lambda*h in {1e-1, 1e-2};
  * against an independent mpmath central difference (80 digits) at lambda*h in {1e-3, 1e-4}, rel <= 1e-6.
"""
import mpmath as mp
import numpy as np
import pytest
import torch

from minimal_kan.core.generating_local import make_generating_stable
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
from minimal_kan.core.shape_estimation import ShapeRange, make_reparam_generating

F64 = torch.float64
N = 20
H = 2.0 / N
TS = np.random.default_rng(3).uniform(-1, 1, 12)


def _cfg(fam, lam):
    if fam == "T":
        return BasisConfig("T", N, gamma=lam, trainable_shape=True)
    return BasisConfig("H", N, p=lam, q=lam, trainable_shape=True)


def _param_name(fam):
    return "gamma" if fam == "T" else "kappa"


def _stable_basis(fam, lam):
    """T: the default make_generating; H_{kappa,kappa}: the stable frame with the single trainable kappa
    (a trainable H built by make_generating keeps the classical frame with two parameters p, q)."""
    cfg = _cfg(fam, lam)
    return MinimalSplineBasis(cfg) if fam == "T" else MinimalSplineBasis(cfg, make_generating_stable(cfg))


def _basis_mp(fam, lam, ts):
    """Independent three-piece formula in the classical frame, mpmath at the working precision."""
    g = mp.mpf(lam)
    h = mp.mpf(2) / N
    x = {j: -1 + j * h for j in range(-2, N + 3)}
    if fam == "T":
        ph = lambda t: [mp.mpf(1), mp.sin(g * t), mp.cos(g * t)]
        dph = lambda t: [mp.mpf(0), g * mp.cos(g * t), -g * mp.sin(g * t)]
    else:
        ph = lambda t: [mp.mpf(1), mp.sinh(g * t), mp.cosh(g * t)]
        dph = lambda t: [mp.mpf(0), g * mp.cosh(g * t), g * mp.sinh(g * t)]
    cr = lambda u, v: [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    dt = lambda u, v: sum(p * q for p, q in zip(u, v))
    d = {j: cr(ph(x[j]), dph(x[j])) for j in range(-2, N + 3)}
    A = {}
    for j in range(-2, N):
        P, Q = ph(x[j + 1]), dph(x[j + 1])
        al = dt(d[j + 2], P) / dt(d[j + 2], Q)
        A[j] = [p - al * q for p, q in zip(P, Q)]
    M = [[mp.mpf(0)] * (N + 2) for _ in ts]
    for i, t in enumerate(ts):
        t = mp.mpf(float(t))
        k = min(int(mp.floor((t + 1) / h)), N - 1)
        F = ph(t)
        for j in (k - 2, k - 1, k):
            if j == k:
                v = dt(d[j], F) / dt(d[j], A[j])
            elif j == k - 1:
                v = (dt(d[j], F) / dt(d[j], A[j])
                     - dt(d[j], A[j + 1]) / dt(d[j], A[j]) * dt(d[j + 1], F) / dt(d[j + 1], A[j + 1]))
            else:
                v = dt(d[j + 3], F) / dt(d[j + 3], A[j])
            M[i][j + 2] = v
    return M


def _dbasis_mp(fam, lam, ts):
    with mp.workdps(80):
        e = mp.mpf(lam) * mp.mpf(10) ** -25
        P, Mm = _basis_mp(fam, mp.mpf(lam) + e, ts), _basis_mp(fam, mp.mpf(lam) - e, ts)
        return np.array([[float((p - m) / (2 * e)) for p, m in zip(rp, rm)] for rp, rm in zip(P, Mm)])


def _jac(basis, t, param):
    """d basis(t) / d param (dense, shape (len(t), N+2)) by autograd."""
    W = basis.basis(t)
    J = np.zeros(tuple(W.shape))
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            if W[i, j].requires_grad:
                g = torch.autograd.grad(W[i, j], [param], retain_graph=True, allow_unused=True)[0]
                J[i, j] = 0.0 if g is None else float(g)
    return J


@pytest.mark.parametrize("fam", ["T", "H"])
@pytest.mark.parametrize("lh", [1e-1, 1e-2])
def test_gradcheck_shape_parameter(fam, lh):
    lam = lh / H
    t = torch.as_tensor(TS, dtype=F64)
    B = _stable_basis(fam, lam)
    key = "gen." + _param_name(fam)

    def f(s):
        return torch.func.functional_call(B, {key: s}, (t,))

    # derivatives are O(lambda h^2) against values O(1): the finite-difference step must not be tiny
    s0 = torch.tensor(lam, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (s0,), eps=1e-3 * lam, atol=1e-11, rtol=1e-5)


@pytest.mark.parametrize("fam", ["T", "H"])
@pytest.mark.parametrize("lh", [1e-3, 1e-4])
def test_autograd_against_mpmath(fam, lh):
    lam = lh / H
    t = torch.as_tensor(TS, dtype=F64)
    B = _stable_basis(fam, lam)
    J = _jac(B, t, getattr(B.gen, _param_name(fam)))
    R = _dbasis_mp(fam, lam, TS)
    rel = np.abs(J - R).max() / np.abs(R).max()
    assert rel <= 1e-6, rel


@pytest.mark.parametrize("fam", ["T", "H"])
@pytest.mark.parametrize("lh", [1.0001e-2, 1e-1])
def test_bounded_reparam_gradient(fam, lh):
    """shape_estimation (bounded trainable lambda*h, lower bound 1e-2): d omega / d theta is accurate."""
    lam = lh / H
    t = torch.as_tensor(TS, dtype=F64)
    cfg = _cfg(fam, lam)
    gen = make_reparam_generating(cfg, ShapeRange())
    B = MinimalSplineBasis(cfg, gen)
    J = _jac(B, t, gen.bounded.theta)
    dlam_dtheta = float(torch.autograd.grad(gen.bounded() / H, gen.bounded.theta)[0])
    R = _dbasis_mp(fam, lam, TS) * dlam_dtheta
    rel = np.abs(J - R).max() / np.abs(R).max()
    assert rel <= 1e-6, rel
