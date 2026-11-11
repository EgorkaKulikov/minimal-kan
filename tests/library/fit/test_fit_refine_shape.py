"""minimal_kan.fit.refine and fit.shape.

refine: the edge function is preserved to <= 1e-12 on nested grids (P, T, H; uniform and
non-uniform), non-nested grids are rejected. shape: the bounded reparametrisation reproduces
core.shape_estimation, dbasis_dshape matches core.shape_derivative and central differences.
"""
import numpy as np
import pytest
import torch

from minimal_kan import basis as MB
from minimal_kan import fit as F
from minimal_kan.core import shape_estimation as CSE
from minimal_kan.core.generating_local import make_generating_stable
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis as CoreBasis
from minimal_kan.core.shape_derivative import dbasis_dshape as core_dbasis_dshape

DT = torch.float64
GENS = {"P": lambda: MB.Poly(), "T": lambda: MB.LocalTrig(1.4), "H": lambda: MB.LocalHyp(0.9)}
TT = torch.linspace(-1.0, 1.0, 1001, dtype=DT)


@pytest.mark.parametrize("fam", list(GENS))
@pytest.mark.parametrize("n_old,n_new", [(6, 12), (5, 15), (7, 7)])
def test_refine_uniform_preserves_edge(fam, n_old, n_new):
    B = MB.MinimalSplineBasis.uniform(n_old, -1.0, 1.0, GENS[fam]())
    c = torch.from_numpy(np.random.default_rng(n_old).normal(size=(3, B.n_basis)))
    c_new, nb = F.refine(B, c, n_new, return_basis=True)
    assert c_new.shape == (3, n_new + 2)
    for d in (0, 1):
        err = float((nb.dense(TT, d) @ c_new.T - B.dense(TT, d) @ c.T).abs().max())
        assert err <= 1e-12 * max(1.0, float((B.dense(TT, d) @ c.T).abs().max()))


@pytest.mark.parametrize("fam", list(GENS))
def test_refine_nonuniform_nested(fam):
    old = torch.tensor([-1.0, -0.6, -0.1, 0.3, 0.55, 1.0], dtype=DT)
    mid = 0.5 * (old[:-1] + old[1:])
    new = torch.sort(torch.cat([old, mid, torch.tensor([0.9], dtype=DT)])).values
    B = MB.MinimalSplineBasis(old, GENS[fam]())
    c = torch.from_numpy(np.random.default_rng(7).normal(size=B.n_basis))
    nb = F.refined_basis(B, new)
    c_new = F.refine(B, c, new)
    assert float((nb.dense(TT) @ c_new - B.dense(TT) @ c).abs().max()) <= 1e-12


def test_refine_rejects_non_nested():
    B = MB.MinimalSplineBasis.uniform(6, -1.0, 1.0, MB.Poly())
    c = torch.zeros(B.n_basis, dtype=DT)
    with pytest.raises(ValueError, match="not nested"):
        F.refine(B, c, 9)                        # 9 intervals do not contain the nodes of 6
    shifted = torch.linspace(-1.0, 1.1, 13, dtype=DT)
    with pytest.raises(ValueError, match="not nested"):
        F.refine(B, c, shifted)
    assert not F.is_nested(B.x, MB.grid.uniform(9, -1.0, 1.0))
    assert F.is_nested(B.x, MB.grid.uniform(12, -1.0, 1.0))


def test_refine_detects_non_nested_space(monkeypatch):
    # nested grids but a different generating space on the new grid: the residual check raises
    B = MB.MinimalSplineBasis.uniform(6, -1.0, 1.0, MB.LocalTrig(1.4))
    c = torch.from_numpy(np.random.default_rng(3).normal(size=B.n_basis))
    other = MB.LocalTrig(2.5)
    import importlib
    mod = importlib.import_module("minimal_kan.fit.refine")
    real = mod.MinimalSplineBasis
    monkeypatch.setattr(mod, "MinimalSplineBasis", lambda nodes, gen: real(nodes, other))
    with pytest.raises(ValueError, match="not exact"):
        F.refine(B, c, 12)


# ---------------------------------------------------------------------------------------------
#  shape
# ---------------------------------------------------------------------------------------------

def test_shape_range_and_bounded_shape_match_core():
    for lo, hi, v in [(1e-2, 3.0, 0.4), (0.1, 2.0, 1.9)]:
        old = CSE.BoundedShape(v, CSE.ShapeRange(lo, hi))
        new = F.BoundedShape(v, F.ShapeRange(lo, hi))
        assert torch.equal(old.theta.detach(), new.theta.detach())
        assert float(new()) == pytest.approx(v, abs=1e-14) and float(old()) == float(new())
        assert old.edge_proximity() == new.edge_proximity()
    with pytest.raises(ValueError):
        F.ShapeRange(0.1, 3.5)
    with pytest.raises(ValueError):
        F.BoundedShape(5.0, F.ShapeRange())


@pytest.mark.parametrize("fam,lam_h", [("T", 0.3), ("T", 2.5), ("H", 0.05), ("H", 1.2)])
def test_reparam_matches_core(fam, lam_h):
    n = 10
    h = 2.0 / n
    lam = lam_h / h
    kw = {"gamma": lam} if fam == "T" else {"p": lam, "q": lam}
    cfg = BasisConfig(fam, n, trainable_shape=True, **kw)
    old_gen = CSE.make_reparam_generating(cfg)
    new_gen = F.make_reparam(fam, lam, h)
    old_b = CoreBasis(cfg, old_gen)
    new_b = MB.MinimalSplineBasis.uniform(n, -1.0, 1.0, new_gen)
    t = torch.linspace(-1.0, 1.0, 301, dtype=DT)
    assert float((old_b.basis(t) - new_b.dense(t)).abs().max()) <= 1e-12
    assert float((old_b.basis(t, 1) - new_b.dense(t, 1)).abs().max()) <= 1e-12 / h
    # gradient in theta through the whole basis
    g_old = torch.autograd.grad(old_b.basis(t).pow(2).sum(), old_gen.bounded.theta)[0]
    g_new = torch.autograd.grad(new_b.dense(t).pow(2).sum(), new_gen.bounded.theta)[0]
    assert float((g_old - g_new).abs()) <= 1e-10 * max(1.0, float(g_old.abs()))


def test_make_reparam_rejects_other_families():
    with pytest.raises(ValueError):
        F.make_reparam("EP", 1.0, 0.1)


SHAPE_CASES = [("T", 0.5, lambda v: MB.LocalTrig(v, trainable=True), "gamma"),
               ("T", 2.0, lambda v: MB.LocalTrig(v, trainable=True), "gamma"),
               ("H", 0.7, lambda v: MB.LocalHyp(v, trainable=True), "kappa"),
               ("H", 2.0, lambda v: MB.LocalHyp(v, trainable=True), "kappa")]


@pytest.mark.parametrize("fam,val,mk,name", SHAPE_CASES)
@pytest.mark.parametrize("deriv", [0, 1])
def test_dbasis_dshape_matches_core_and_central_difference(fam, val, mk, name, deriv):
    n = 10
    t = torch.linspace(-0.97, 0.97, 41, dtype=DT)
    B = MB.MinimalSplineBasis.uniform(n, -1.0, 1.0, mk(val))
    D = F.dbasis_dshape(B, t, name, deriv)
    kw = {"gamma": val} if fam == "T" else {"p": val, "q": val}
    cfg = BasisConfig(fam, n, trainable_shape=True, **kw)
    ob = CoreBasis(cfg) if fam == "T" else CoreBasis(cfg, make_generating_stable(cfg))
    assert float((D - core_dbasis_dshape(ob, t, name, deriv)).abs().max()) <= 1e-12
    eps = 1e-6
    up = MB.MinimalSplineBasis.uniform(n, -1.0, 1.0, mk(val + eps)).dense(t, deriv).detach()
    dn = MB.MinimalSplineBasis.uniform(n, -1.0, 1.0, mk(val - eps)).dense(t, deriv).detach()
    fd = (up - dn) / (2.0 * eps)
    assert float((D - fd).abs().max()) <= 1e-7 * max(1.0, float(fd.abs().max()))


def test_edge_dshape_and_reparam_theta():
    B = MB.MinimalSplineBasis.uniform(8, -1.0, 1.0, MB.LocalTrig(1.2, trainable=True))
    c = torch.from_numpy(np.random.default_rng(5).normal(size=B.n_basis))
    t = torch.linspace(-1.0, 1.0, 33, dtype=DT)
    assert torch.allclose(F.edge_dshape(B, c, t, "gamma"), F.dbasis_dshape(B, t, "gamma") @ c,
                          rtol=0, atol=1e-15)
    R = MB.MinimalSplineBasis.uniform(8, -1.0, 1.0, F.make_reparam("T", 1.2, 0.25))
    assert F.dbasis_dshape(R, t, "bounded.theta").shape == (33, R.n_basis)
    with pytest.raises(ValueError, match="no trainable shape parameter"):
        F.dbasis_dshape(MB.MinimalSplineBasis.uniform(8, -1.0, 1.0, MB.Poly()), t, "gamma")


def test_shape_trajectory():
    tr = F.ShapeTrajectory()
    assert tr.edge_fraction() == 0.0
    for s, e in enumerate([0.1, 0.96, 0.99, 0.2]):
        tr.record(s, 0.5, 2.5, e, 1.0)
    assert tr.edge_fraction() == 0.5 and tr.final() == (0.5, 2.5)
