#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EP / ET families (grant-kan branch): partition of unity, reproduction of V_phi,
C^1 at the nodes, agreement with an independent mpmath reference in the raw
parametrisation (1, e^{l1 t}, e^{l2 t}) / (1, e^{-mu t}cos, e^{-mu t}sin).
Tolerances, never bitwise comparisons (platform-dependent last bits)."""
import mpmath as mp
import pytest
import torch

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis

F64 = torch.float64
CASES = [("EP", dict(l1=-2.0, l2=1.5)), ("EP", dict(l1=0.7, l2=3.0)),
         ("ET", dict(mu=0.8, gamma=1.4)), ("ET", dict(mu=-0.5, gamma=1.2))]
NS = (4, 16, 64)


def _raw(fam, kw, t, d):
    """Raw generating functions of the same space, as torch (for reproduction)."""
    if fam == "EP":
        l1, l2 = kw["l1"], kw["l2"]
        return [l1 ** d * torch.exp(l1 * t), l2 ** d * torch.exp(l2 * t)]
    mu, g = kw["mu"], kw["gamma"]
    e, c, s = torch.exp(-mu * t), torch.cos(g * t), torch.sin(g * t)
    if d == 0:
        return [e * c, e * s]
    return [e * (-mu * c - g * s), e * (-mu * s + g * c)]


@pytest.mark.parametrize("fam,kw", CASES)
@pytest.mark.parametrize("n", NS)
def test_partition_of_unity(fam, kw, n):
    B = MinimalSplineBasis(BasisConfig(fam, n, **kw))
    t = torch.linspace(-1, 1, 1001, dtype=F64)
    assert float((B.basis(t, 0).sum(-1) - 1).abs().max()) < 1e-12
    assert float(B.basis(t, 1).sum(-1).abs().max()) < 1e-9 * max(1, n)


@pytest.mark.parametrize("fam,kw", CASES)
@pytest.mark.parametrize("n", NS)
def test_reproduction(fam, kw, n):
    """Least squares of e^{l t} (or the damped pair) in S_phi(X) is exact (f in V_phi)."""
    B = MinimalSplineBasis(BasisConfig(fam, n, **kw))
    t = torch.linspace(-1, 1, 6 * n + 7, dtype=F64)
    M = B.basis(t, 0)
    for f in _raw(fam, kw, t, 0):
        c = torch.linalg.lstsq(M, f[:, None]).solution
        err = float((M @ c - f[:, None]).abs().max() / f.abs().max())
        assert err < 1e-11, err


@pytest.mark.parametrize("fam,kw", CASES)
@pytest.mark.parametrize("n", (4, 16))
def test_c1_at_nodes(fam, kw, n):
    B = MinimalSplineBasis(BasisConfig(fam, n, **kw))
    for k in range(1, n):
        x = torch.tensor([B.cfg.a + k * B.cfg.h], dtype=F64)
        for d in (0, 1):
            left = B.basis(x, d, force_k=torch.tensor([k - 1]))
            right = B.basis(x, d, force_k=torch.tensor([k]))
            assert float((left - right).abs().max()) < 1e-10 * (1 + n * d)


def _ref_omega(fam, kw, n, tt, d):
    mp.mp.dps = 40
    a, h = mp.mpf(-1), mp.mpf(2) / n
    X = [a + j * h for j in range(-2, n + 3)]

    def phi(t, der):
        if fam == "EP":
            l1, l2 = mp.mpf(kw["l1"]), mp.mpf(kw["l2"])
            return mp.matrix([der == 0, l1 ** der * mp.e ** (l1 * t), l2 ** der * mp.e ** (l2 * t)])
        mu, g = mp.mpf(kw["mu"]), mp.mpf(kw["gamma"])
        e, c, s = mp.e ** (-mu * t), mp.cos(g * t), mp.sin(g * t)
        if der == 0:
            return mp.matrix([1, e * c, e * s])
        return mp.matrix([0, e * (-mu * c - g * s), e * (-mu * s + g * c)])

    def cr(u, v):
        return mp.matrix([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])

    k = min(max(int(mp.floor((mp.mpf(tt) - a) / h)), 0), n - 1)
    A = mp.matrix(3, 3)
    for c, m in enumerate((k - 2, k - 1, k)):
        P1, Q1 = phi(X[m + 3], 0), phi(X[m + 3], 1)
        D = cr(phi(X[m + 4], 0), phi(X[m + 4], 1))
        al = sum(D[i] * P1[i] for i in range(3)) / sum(D[i] * Q1[i] for i in range(3))
        for r in range(3):
            A[r, c] = P1[r] - al * Q1[r]
    return k, mp.lu_solve(A, phi(mp.mpf(tt), d))


@pytest.mark.parametrize("fam,kw", CASES)
@pytest.mark.parametrize("n", (8, 32))
def test_against_mpmath_reference(fam, kw, n):
    B = MinimalSplineBasis(BasisConfig(fam, n, **kw))
    for tt in (-0.93, -0.31, 0.07, 0.55, 1.0):
        for d in (0, 1):
            k, w = _ref_omega(fam, kw, n, tt, d)
            got = B.basis(torch.tensor([tt], dtype=F64), d)[0]
            scale = max(1.0, max(abs(float(x)) for x in w))
            for i in range(3):
                assert abs(float(got[k + i]) - float(w[i])) < 1e-12 * scale * (1 + n * d)


def test_config_preconditions():
    with pytest.raises(ValueError):
        BasisConfig("EP", 8, l1=1.0, l2=1.0)
    with pytest.raises(ValueError):
        BasisConfig("EP", 8, l1=0.0, l2=1.0)
    with pytest.raises(ValueError):
        BasisConfig("ET", 8, mu=0.5, gamma=-1.0)
    with pytest.raises(ValueError):
        BasisConfig("ET", 8, mu=0.5, gamma=1.0, shift=False)
    with pytest.raises(ValueError):
        BasisConfig("T", 8, gamma=1.0, mu=0.5)
    with pytest.raises(ValueError):
        BasisConfig("TE", 8)
