#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""generating_local: T_gamma / H_{kappa,kappa} frames well-conditioned at small lambda*h.

Reference: an independent mpmath (50 digits) implementation of the chain and the three-piece formula
(paper M, eq:aN and the representation theorem) in the classical frames (1, sin, cos) / (1, sinh, cosh).
Defect being fixed: the old frames compute the chain by cancellation, the basis error grows like
eps/c^2 (c = lambda h) — 4.6e-12 at c = 1e-2, 3e-4 at c = 1e-6; the new frames must stay at rounding level
down to c = 1e-6. Since 2026-11-10 the new frames are the default of make_generating; the classical ones
are make_generating(cfg, stable=False).
"""
import mpmath as mp
import numpy as np
import pytest
import torch

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis, make_generating
from minimal_kan.core.generating_local import LocalHypGenerating, LocalTrigGenerating, make_generating_stable
from minimal_kan.core.shape_derivative import dbasis_dshape

F64 = torch.float64
mp.mp.dps = 50


def _ref(fam, lam, n, ts, a=-1.0, b=1.0):
    with mp.workdps(50):                       # independent of mp.dps set by other test modules
        return _ref50(fam, lam, n, ts, a, b)


def _ref50(fam, lam, n, ts, a=-1.0, b=1.0):
    g = mp.mpf(lam)
    h = (mp.mpf(b) - mp.mpf(a)) / n
    x = {j: mp.mpf(a) + j * h for j in range(-2, n + 3)}
    if fam == "T":
        ph = lambda t: [mp.mpf(1), mp.sin(g * t), mp.cos(g * t)]
        dph = lambda t: [mp.mpf(0), g * mp.cos(g * t), -g * mp.sin(g * t)]
    else:
        ph = lambda t: [mp.mpf(1), mp.sinh(g * t), mp.cosh(g * t)]
        dph = lambda t: [mp.mpf(0), g * mp.cosh(g * t), g * mp.sinh(g * t)]
    cr = lambda u, v: [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    dt = lambda u, v: sum(p * q for p, q in zip(u, v))
    d = {j: cr(ph(x[j]), dph(x[j])) for j in range(-2, n + 3)}
    A = {}
    for j in range(-2, n):
        P, Q = ph(x[j + 1]), dph(x[j + 1])
        al = dt(d[j + 2], P) / dt(d[j + 2], Q)
        A[j] = [p - al * q for p, q in zip(P, Q)]
    M = np.zeros((len(ts), n + 2))
    for i, t in enumerate(ts):
        t = mp.mpf(float(t))
        k = min(int(mp.floor((t - mp.mpf(a)) / h)), n - 1)
        F = ph(t)
        for j in (k - 2, k - 1, k):
            if j == k:
                v = dt(d[j], F) / dt(d[j], A[j])
            elif j == k - 1:
                v = (dt(d[j], F) / dt(d[j], A[j])
                     - dt(d[j], A[j + 1]) / dt(d[j], A[j]) * dt(d[j + 1], F) / dt(d[j + 1], A[j + 1]))
            else:
                v = dt(d[j + 3], F) / dt(d[j + 3], A[j])
            M[i, j + 2] = float(v)
    return M


def _cfg(fam, lam, n):
    return BasisConfig(family="T", n=n, gamma=lam) if fam == "T" else BasisConfig(family="H", n=n, p=lam, q=lam)


@pytest.mark.parametrize("fam", ["T", "H"])
@pytest.mark.parametrize("c", [2.0, 1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6])
def test_against_mpmath(fam, c):
    n = 32
    lam = c * n / 2.0
    ts = np.random.default_rng(7).uniform(-1, 1, 80)
    cfg = _cfg(fam, lam, n)
    B = MinimalSplineBasis(cfg, generating=make_generating_stable(cfg))
    got = B.basis(torch.as_tensor(ts, dtype=F64)).detach().numpy()
    assert np.max(np.abs(got - _ref(fam, lam, n, ts))) < 5e-14
    assert np.max(np.abs(got.sum(1) - 1.0)) < 5e-14


@pytest.mark.parametrize("fam", ["T", "H"])
def test_old_frame_defect_documented(fam):
    """The classical frame (stable=False) has error ~eps/c^2; at c = 1e-4 it is > 1e-10 (why the new frame exists)."""
    n, c = 32, 1e-4
    lam = c * n / 2.0
    ts = np.random.default_rng(8).uniform(-1, 1, 40)
    cfg = _cfg(fam, lam, n)
    old = MinimalSplineBasis(cfg, generating=make_generating(cfg, stable=False))
    err = np.max(np.abs(old.basis(torch.as_tensor(ts, dtype=F64)).detach().numpy() - _ref(fam, lam, n, ts)))
    assert err > 1e-10


@pytest.mark.parametrize("fam", ["T", "H"])
@pytest.mark.parametrize("c", [1e-4, 1e-6])
def test_default_path_is_stable(fam, c):
    """MinimalSplineBasis(cfg) without an explicit generating function is at rounding level (default frame)."""
    n = 32
    lam = c * n / 2.0
    ts = np.random.default_rng(8).uniform(-1, 1, 40)
    cfg = _cfg(fam, lam, n)
    B = MinimalSplineBasis(cfg)
    assert isinstance(B.gen, LocalTrigGenerating if fam == "T" else LocalHypGenerating)
    got = B.basis(torch.as_tensor(ts, dtype=F64)).detach().numpy()
    assert np.max(np.abs(got - _ref(fam, lam, n, ts))) <= 1e-13
    stab = MinimalSplineBasis(cfg, generating=make_generating_stable(cfg)).basis(torch.as_tensor(ts, dtype=F64))
    assert np.array_equal(got, stab.detach().numpy())


def test_factory_dispatch():
    assert isinstance(make_generating_stable(BasisConfig(family="T", n=8, gamma=2.0)), LocalTrigGenerating)
    assert isinstance(make_generating_stable(BasisConfig(family="H", n=8, p=1.5, q=1.5)), LocalHypGenerating)
    g = make_generating_stable(BasisConfig(family="H", n=8, p=1.0, q=2.0, shift=False))
    assert not isinstance(g, LocalHypGenerating)
    assert make_generating_stable(BasisConfig(family="B", n=8)).family == "B"


@pytest.mark.parametrize("fam,lam,name", [("T", 2.3, "gamma"), ("T", 0.05, "gamma"),
                                          ("H", 1.7, "kappa"), ("H", 0.05, "kappa")])
def test_shape_derivative(fam, lam, name):
    """eq:ds-omega with the new frame: equals the old frame at moderate lam, and a central difference."""
    n = 16
    t = torch.linspace(-1, 1, 201, dtype=F64)
    cfg = _cfg(fam, lam, n)
    new = dbasis_dshape(MinimalSplineBasis(cfg, generating=make_generating_stable(cfg)), t, name)
    e = 1e-5 * lam

    def bas(v):
        c = _cfg(fam, v, n)
        return MinimalSplineBasis(c, generating=make_generating_stable(c)).basis(t).detach()
    fd = (bas(lam + e) - bas(lam - e)) / (2 * e)
    scale = float(new.abs().max())
    assert float((new - fd).abs().max()) <= 1e-6 * max(scale, 1e-3)
    if lam > 1.0:
        old = dbasis_dshape(MinimalSplineBasis(cfg, generating=make_generating(cfg, stable=False)), t, name)
        assert float((new - old).abs().max()) <= 1e-10 * scale


def test_trainable_autograd_matches_formula():
    cfg = BasisConfig(family="T", n=12, gamma=1.3, trainable_shape=True)
    B = MinimalSplineBasis(cfg, generating=make_generating_stable(cfg))
    t = torch.linspace(-1, 1, 33, dtype=F64)
    vals, idx = B.basis_sparse(t, 0)
    J = torch.zeros(t.numel(), cfg.n_basis, dtype=F64)
    for i in range(t.numel()):
        for c in range(3):
            J[i, idx[i, c]] = torch.autograd.grad(vals[i, c], [B.gen.gamma], retain_graph=True)[0]
    D = dbasis_dshape(B, t, "gamma")
    assert float((J - D).detach().abs().max()) < 1e-10


def test_edges12_stable_switch():
    """edges12 uses the stable frames by default; use_stable_ms is a compatibility no-op (no global switch)."""
    from minimal_kan.bench.grant_bench import edges12 as E
    from minimal_kan.bench.grant_bench import edges12_stable as ES
    s = E.spec("ms", 386, family="T", gamma=1.6)          # gamma h ~ 0.008: the classical frame is defective
    t = np.linspace(-1, 1, 501)
    feat_before = E._FEAT["ms"]
    ES.use_stable_ms(True)
    assert ES.stable_ms_enabled()
    assert E._FEAT["ms"] is feat_before                   # nothing patched in edges12
    F = E.features(s, t)
    assert np.max(np.abs(F.sum(1) - 1.0)) < 5e-15
    with pytest.warns(DeprecationWarning):
        ES.use_stable_ms(False)
    assert ES.stable_ms_enabled() and E._FEAT["ms"] is feat_before
    assert np.array_equal(ES.features(s, t), F)
