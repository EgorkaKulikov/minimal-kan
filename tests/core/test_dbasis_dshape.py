#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dbasis_dshape (eq:ds-omega, paper M, P5) against autograd and central differences
for T, H, EP, ET. Relative tolerances in double; not bitwise."""
import pytest
import torch

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
from minimal_kan.core.shape_derivative import dbasis_dshape, edge_dshape

F64 = torch.float64
CASES = [("T", dict(gamma=2.3), "gamma"),
         ("H", dict(p=1.7, q=1.7), "kappa"),
         ("H", dict(p=1.0, q=2.5, shift=False), "p"),
         ("H", dict(p=1.0, q=2.5, shift=False), "q"),
         ("EP", dict(l1=-2.0, l2=1.5), "l1"),
         ("EP", dict(l1=-2.0, l2=1.5), "l2"),
         ("ET", dict(mu=0.8, gamma=1.4), "mu"),
         ("ET", dict(mu=0.8, gamma=1.4), "gamma")]


def _points():
    g = torch.Generator().manual_seed(0)
    t = torch.rand(40, dtype=F64, generator=g) * 2 - 1
    return torch.cat([t, torch.tensor([-1.0, 1.0], dtype=F64)])


def _autograd(B, t, name, d):
    prm = [B.gen.p, B.gen.q] if name == "kappa" else [getattr(B.gen, name)]
    vals, idx = B.basis_sparse(t, d)
    J = torch.zeros(t.numel(), B.cfg.n_basis, dtype=F64)
    for i in range(t.numel()):
        for c in range(3):
            gs = torch.autograd.grad(vals[i, c], prm, retain_graph=True)
            J[i, idx[i, c]] = sum(gs)
    return J


@pytest.mark.parametrize("fam,kw,name", CASES)
@pytest.mark.parametrize("n", (8, 32))
@pytest.mark.parametrize("d", (0, 1))
def test_against_autograd(fam, kw, name, n, d):
    B = MinimalSplineBasis(BasisConfig(fam, n, trainable_shape=True, **kw))
    t = _points()
    D = dbasis_dshape(B, t, name, d).detach()
    J = _autograd(B, t, name, d)
    rel = float((D - J).abs().max() / J.abs().max())
    assert rel < 1e-8, rel


def _shifted(fam, kw, name, v):
    k2 = dict(kw)
    if name == "kappa":
        k2["p"] = k2["q"] = v
    else:
        k2[name] = v
    return BasisConfig(fam, 8, **k2)


@pytest.mark.parametrize("fam,kw,name", CASES)
@pytest.mark.parametrize("d", (0, 1))
def test_against_central_difference(fam, kw, name, d):
    t = torch.linspace(-1, 1, 201, dtype=F64)
    s0 = kw["p"] if name == "kappa" else kw[name]
    B = MinimalSplineBasis(_shifted(fam, kw, name, s0))
    D = dbasis_dshape(B, t, name, d)
    h = 1e-4 * max(1.0, abs(s0))
    up = MinimalSplineBasis(_shifted(fam, kw, name, s0 + h)).basis(t, d)
    dn = MinimalSplineBasis(_shifted(fam, kw, name, s0 - h)).basis(t, d)
    fd = (up - dn) / (2 * h)
    rel = float((D - fd).abs().max() / fd.abs().max())
    assert rel < 1e-6, rel


@pytest.mark.parametrize("fam,kw,name", CASES)
def test_partition_of_unity_derivative(fam, kw, name):
    B = MinimalSplineBasis(BasisConfig(fam, 16, **kw))
    t = torch.linspace(-1, 1, 301, dtype=F64)
    for d in (0, 1):
        assert float(dbasis_dshape(B, t, name, d).sum(-1).abs().max()) < 1e-9


def test_edge_dshape_matches_dense():
    B = MinimalSplineBasis(BasisConfig("ET", 12, mu=0.4, gamma=2.0))
    c = torch.linspace(-1, 2, B.cfg.n_basis, dtype=F64)
    t = torch.linspace(-1, 1, 77, dtype=F64)
    dense = dbasis_dshape(B, t, "gamma") @ c
    assert float((edge_dshape(B, c, t, "gamma") - dense).abs().max()) < 1e-12


def test_bad_names():
    with pytest.raises(ValueError):
        dbasis_dshape(MinimalSplineBasis(BasisConfig("B", 8)), torch.zeros(3, dtype=F64), "gamma")
    with pytest.raises(ValueError):
        dbasis_dshape(MinimalSplineBasis(BasisConfig("H", 8, p=1.0, q=1.0)),
                      torch.zeros(3, dtype=F64), "p")
