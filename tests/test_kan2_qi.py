"""Tests of kan2.qi."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

from minimal_kan.kan2 import grids  # noqa: E402
from minimal_kan.kan2.basis import MinimalSplineBasis  # noqa: E402
from minimal_kan.kan2.families import ExpTrig, Hyp, TExp  # noqa: E402
from minimal_kan.kan2.generating import Poly, Trig  # noqa: E402
from minimal_kan.kan2.qi import make_qi  # noqa: E402

DT = torch.float64
FAMS = {"B": lambda: Poly(), "T2": lambda: Trig(2.0), "H22": lambda: Hyp(2.0, 2.0),
        "TE2": lambda: TExp(2.0), "ET12": lambda: ExpTrig(1.0, 2.0)}
GRIDS = ("uniform", "shishkin", "geometric", "random_perturbed")


def make_grid(kind, n):
    if kind == "uniform":
        return grids.uniform(n)
    if kind == "shishkin":  # shishkin_right needs even N: n=5 -> 6
        return grids.shishkin_right(n + n % 2, 1e-2)
    if kind == "geometric":
        return grids.geometric(n, 0.8)
    return grids.random_perturbed(n, seed=7)


CASES = [(g, n, f) for g in GRIDS for n in (5, 20) for f in FAMS]


@pytest.fixture(params=CASES, ids=lambda c: f"{c[0]}-n{c[1]}-{c[2]}")
def basis(request):
    g, n, f = request.param
    return MinimalSplineBasis(make_grid(g, n), FAMS[f]())


def tgrid(B, m=801):
    return torch.linspace(B.a, B.b, m, dtype=DT)


@pytest.mark.parametrize("kind", ["theta", "interp"])
def test_projector(basis, kind):
    """Lambda A = I_N: projector onto S."""
    Q = make_qi(kind, basis)
    E = Q.matrix() @ basis.eval(Q.points()) - torch.eye(basis.n_basis, dtype=DT)
    assert float(E.abs().max()) <= 1e-12


def test_theta_local_and_reproduction(basis):
    """c = Lambda phi_i(tau) are the chain coefficients [a_j]_i: checked through
    sum_j c_j omega_j = phi_i on [a,b] (the omega_j are a basis)."""
    Q = make_qi("theta", basis)
    assert Q.matrix().shape == (basis.n_basis, 2 * basis.n + 1)
    assert Q.stencil_width() <= 5
    c = Q.apply(basis.gen.phi(Q.points()).T)          # (3, N)
    t = tgrid(basis)
    F = basis.gen.phi(t)
    err = (basis.eval(t) @ c.T - F).abs().amax(0) / F.abs().amax(0)
    assert float(err.max()) <= 1e-11, err.tolist()


@pytest.mark.parametrize("g", GRIDS)
def test_theta_stencil_width_independent_of_n(g):
    ws = {make_qi("theta", MinimalSplineBasis(make_grid(g, n), Trig(2.0))).stencil_width()
          for n in (5, 20, 60)}
    assert ws == {5}


def test_schoenberg_constants(basis):
    Q = make_qi("schoenberg", basis)
    assert Q.points().numel() == basis.n_basis
    c = Q.apply(torch.ones(basis.n_basis, dtype=DT))
    assert torch.equal(c, torch.ones(basis.n_basis, dtype=DT))
    assert float((basis.eval(tgrid(basis)) @ c - 1).abs().max()) <= 1e-12


def test_nodes_rank(basis):
    Q = make_qi("nodes", basis)
    assert Q.matrix().shape == (basis.n_basis, basis.n + 1)
    assert int(torch.linalg.matrix_rank(Q.matrix())) <= basis.n + 1


@pytest.mark.parametrize("g", GRIDS)
@pytest.mark.parametrize("f", list(FAMS))
def test_theta_points_explicit(g, f):
    """F4 (validation r1): points() of 'theta' = (x_0, xb_0, x_1, ..., xb_{n-1}, x_n),
    xb_k = x_k + h_k/2, to 1e-15 on every grid and family."""
    x = make_grid(g, 20)
    tau = make_qi("theta", MinimalSplineBasis(x, FAMS[f]())).points()
    ref = []
    for k in range(x.numel() - 1):
        ref += [float(x[k]), float(x[k]) + 0.5 * (float(x[k + 1]) - float(x[k]))]
    ref.append(float(x[-1]))
    assert tau.shape == (len(ref),)
    assert float((tau - torch.tensor(ref, dtype=DT)).abs().max()) <= 1e-15


@pytest.mark.parametrize("n", [5, 20])
def test_theta_poly_uniform_weights(n):
    """Control (B, uniform): interior (1/14,-2/7,10/7,-2/7,1/14); j=-2: (5/2,-2,1/2) and
    j=-1: (-1/2,2,-1/2) on (x_0, xb_0, x_1); mirrored at the right end."""
    L = make_qi("theta", MinimalSplineBasis(grids.uniform(n), Poly())).matrix()
    ref = torch.tensor([1 / 14, -2 / 7, 10 / 7, -2 / 7, 1 / 14], dtype=DT)
    for j in range(n - 2):
        S = [2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 5, 2 * j + 6]
        assert float((L[j + 2, S] - ref).abs().max()) <= 1e-13, j
        assert int(L[j + 2].count_nonzero()) == 5
    M = L.shape[1]
    for r, S, wr in ((0, [0, 1, 2], [2.5, -2.0, 0.5]), (1, [0, 1, 2], [-0.5, 2.0, -0.5]),
                     (n, [M - 3, M - 2, M - 1], [-0.5, 2.0, -0.5]),
                     (n + 1, [M - 3, M - 2, M - 1], [0.5, -2.0, 2.5])):
        assert float((L[r, S] - torch.tensor(wr, dtype=DT)).abs().max()) <= 1e-13, r
        assert int(L[r].count_nonzero()) == 3
