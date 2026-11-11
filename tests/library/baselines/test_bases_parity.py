"""New edge bases reproduce the former copies (values <=1e-12; derivatives where defined).

The former side is a golden fixture (tests/library/data/golden/baselines_bases.*), produced by the former
core.competing_bases, kan2.competitors, bench.baseline_kan and grant_bench.sparse_bspline with exactly
these inputs.
"""
import math

import pytest
import torch

import minimal_kan.baselines as NB
from mk_golden import load

DT = torch.float64
TOL = 1e-12
A, V = load("baselines_bases")


def _t(lo=-1.3, hi=1.3, n=97, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (lo + (hi - lo) * torch.rand(n, 3, generator=g, dtype=DT))


def close(a, b, tol=TOL):
    assert a.shape == b.shape
    assert torch.allclose(a, b, rtol=0.0, atol=tol * max(1.0, float(b.abs().max())))


@pytest.mark.parametrize("kind", ["fourier", "sine", "chebyshev"])
@pytest.mark.parametrize("n_basis", [1, 2, 5, 8])
@pytest.mark.parametrize("ab", [(-1.0, 1.0), (-0.5, 2.0)])
def test_core_structured_bases(kind, n_basis, ab):
    if kind == "sine" and n_basis < 1:
        pytest.skip()
    new = NB.structured_basis(kind, n_basis, *ab)
    k = f"core_structured/{kind}/{n_basis}/{ab[0]}_{ab[1]}"
    close(new(_t()), A[k + "/out"])
    assert new.n_basis == V[k + "/n_basis"]
    assert abs(new.clip_fraction() - V[k + "/clip_fraction"]) < 1e-15


@pytest.mark.parametrize("deg", [0, 1, 4, 9])
@pytest.mark.parametrize("d", [0, 1, 2])
def test_kan2_chebyshev(deg, d):
    new = NB.kan2_chebyshev(deg, -0.5, 2.0)
    close(new.eval(_t(-0.5, 2.0), d), A[f"kan2_cheb/{deg}/{d}"])


@pytest.mark.parametrize("K", [1, 3, 6])
@pytest.mark.parametrize("d", [0, 1, 2])
def test_kan2_fourier(K, d):
    new = NB.kan2_fourier(K, 0.0, 3.0)
    close(new.eval(_t(0.0, 3.0), d), A[f"kan2_fourier/{K}/{d}"])
    assert new.n_basis == V[f"kan2_fourier/{K}/{d}/n_basis"]


@pytest.mark.parametrize("m,width", [(2, None), (7, None), (7, 0.3)])
@pytest.mark.parametrize("d", [0, 1, 2])
def test_kan2_rbf(m, width, d):
    new = NB.kan2_rbf(m, -1.0, 2.0, width)
    close(new.eval(_t(-1.5, 2.5), d), A[f"kan2_rbf/{m}/{width}/{d}"])


@pytest.mark.parametrize("n", [1, 4, 11])
@pytest.mark.parametrize("d", [0, 1, 2])
def test_kan2_cubic_bspline(n, d):
    new = NB.kan2_cubic_bspline(n, 0.0, 1.0)
    close(new.eval(_t(-0.2, 1.2), d), A[f"kan2_cubic/{n}/{d}"])
    assert new.n_basis == V[f"kan2_cubic/{n}/{d}/n_basis"] == n + 3


@pytest.mark.parametrize("G,k", [(1, 1), (5, 3), (8, 2), (3, 4)])
def test_baseline_kan_bspline_basis(G, k):
    new = NB.BSplineBasis(G, k, -1.0, 2.0, clamp=True)
    close(new(_t(-1.5, 2.5)), A[f"bk_bspline/{G}/{k}/out"])
    assert new.n_basis == V[f"bk_bspline/{G}/{k}/n_basis"]
    assert abs(new.clip_fraction() - V[f"bk_bspline/{G}/{k}/clip_fraction"]) < 1e-15


def test_cardinal_equals_cox_de_boor_inside():
    t = _t(-1.0, 1.0)
    a = NB.BSplineBasis(6, 3, -1.0, 1.0, method="cardinal")
    b = NB.BSplineBasis(6, 3, -1.0, 1.0)
    close(a(t), b(t))


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("need_d", [True, False])
def test_bspline_sparse(k, need_d):
    n = NB.bspline_sparse(_t(-1.4, 1.4), 7, k, -1.0, 1.0, need_d)
    key = f"bspline_sparse/{k}/{need_d}"
    close(n[0], A[key + "/vals"])
    assert torch.equal(n[2], A[key + "/idx"])
    if need_d:
        close(n[1], A[key + "/dvals"])
    else:
        assert n[1] is None and V[key + "/d_is_none"]


def test_rejects_bad_options():
    with pytest.raises(ValueError):
        NB.ChebyshevBasis(3, input_map="nope")
    with pytest.raises(ValueError):
        NB.FourierBasis(3, order="nope")
    with pytest.raises(ValueError):
        NB.BSplineBasis(5, 2, method="cardinal")
    with pytest.raises(ValueError):
        NB.ChebyshevBasis(3, input_map="tanh").eval(torch.zeros(3, dtype=DT), 1)
    with pytest.raises(ValueError):
        NB.ChebyshevBasis(3, method="trig").eval(torch.zeros(3, dtype=DT), 1)


def test_float32_input_kept_without_cast():
    b = NB.ChebyshevBasis(4, input_map="tanh")
    assert b(torch.zeros(3, dtype=torch.float32)).dtype == torch.float32
    assert NB.kan2_chebyshev(4)(torch.zeros(3, dtype=torch.float32)).dtype == DT


def test_fourier_derivative_matches_autograd():
    b = NB.FourierBasis(3, -1.0, 2.0)
    t = _t(-1.0, 2.0)[:, 0].clone().requires_grad_(True)
    v = b(t)
    g = torch.stack([torch.autograd.grad(v[:, i].sum(), t, retain_graph=True)[0]
                     for i in range(b.n_basis)], -1)
    close(b.eval(t.detach(), 1), g, 1e-10)
    assert math.isclose(float(b.freq[0]), math.pi)
