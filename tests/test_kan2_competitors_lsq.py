"""Конкурирующие базисы ребра, прямой МНК, линейные ОДУ 2-го порядка."""
import math
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from kan2.basis import MinimalSplineBasis  # noqa: E402
from kan2.competitors import (CubicBSplineBasis, ChebyshevBasis, FourierBasis,  # noqa: E402
                              GaussianRBFBasis, BasisKANLayer, MLP,
                              mlp_width_for_budget)
from kan2.families import Hyp, TExp  # noqa: E402
from kan2.generating import Poly, Trig  # noqa: E402
from kan2.grids import uniform  # noqa: E402
from kan2.lsq import (Reflected, evaluate, fit_edge, rel_linf,  # noqa: E402
                      solve_linear_ode)

DT = torch.float64


def _pts(a, b, m=157, seed=0):
    g = torch.Generator().manual_seed(seed)
    return a + (b - a) * torch.rand(m, generator=g, dtype=DT)


def _autograd(basis, t, d):
    t = t.clone().requires_grad_(True)
    V = basis.eval(t, d - 1)
    cols = [torch.autograd.grad(V[:, k].sum(), t, retain_graph=True)[0]
            for k in range(V.shape[-1])]
    return torch.stack(cols, -1)


def _close(x, ref, tol):
    assert float((x - ref).abs().max()) <= tol * max(1.0, float(ref.abs().max()))


BASES = [CubicBSplineBasis(7, -1.0, 2.0), ChebyshevBasis(9, 0.0, 3.0),
         FourierBasis(5, -1.0, 1.0), GaussianRBFBasis(9, -2.0, 1.0)]


@pytest.mark.parametrize("basis", BASES, ids=lambda b: type(b).__name__)
@pytest.mark.parametrize("d", [1, 2])
def test_derivs_vs_autograd(basis, d):
    t = _pts(basis.a, basis.b)
    _close(basis.eval(t, d), _autograd(basis, t, d), 1e-12)


def test_bspline_partition_and_cubic():
    bs = CubicBSplineBasis(7, -1.0, 2.0)
    t = torch.linspace(-1.0, 2.0, 301, dtype=DT)
    assert float((bs.eval(t).sum(-1) - 1.0).abs().max()) < 1e-13
    for d in (1, 2):
        assert float(bs.eval(t, d).sum(-1).abs().max()) < 1e-11
    y = 1.0 - 2.0 * t + 3.0 * t ** 2 - 0.5 * t ** 3
    c, _ = fit_edge(bs, t, y)
    assert rel_linf(evaluate(bs, c, t), y)[0] < 1e-11


def test_chebyshev_reproduces_poly():
    cb = ChebyshevBasis(8, 0.0, 3.0)
    t = torch.linspace(0.0, 3.0, 200, dtype=DT)
    coef = [0.3, -1.0, 0.5, 0.2, -0.1, 0.05, -0.02, 0.004, -0.0005]
    y = sum(c * (t - 1.5) ** k for k, c in enumerate(coef))
    c, _ = fit_edge(cb, t, y)
    assert rel_linf(evaluate(cb, c, t), y)[0] < 1e-12


@pytest.mark.parametrize("budget", [50, 200, 1000])
@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 1, 2)])
def test_mlp_width_for_budget(budget, shape):
    n_in, n_out, depth = shape
    w, p = mlp_width_for_budget(n_in, n_out, depth, budget)
    assert abs(p - budget) / budget <= 0.05
    assert MLP([n_in] + [w] * depth + [n_out]).n_params() == p


def test_basis_kan_layer_shapes():
    layer = BasisKANLayer(2, 3, [ChebyshevBasis(4), FourierBasis(2)])
    y = layer(torch.zeros(5, 2, dtype=DT))
    assert y.shape == (5, 3) and layer.n_params() == 3 * (5 + 5)


def _colloc(x, theta, with_nodes=True):
    inner = x[:-1] + theta * (x[1:] - x[:-1])
    return torch.cat([x, inner]) if with_nodes else inner


def _ode_err(basis, a, f, u, lo, hi, x, theta=0.5, with_nodes=True):
    bc = [(lo, 0, float(u(torch.tensor(lo, dtype=DT)))),
          (hi, 0, float(u(torch.tensor(hi, dtype=DT))))]
    sol = solve_linear_ode(basis, a, f, _colloc(x, theta, with_nodes), bc)
    tt = torch.linspace(lo, hi, 2001, dtype=DT)
    return rel_linf(evaluate(basis, sol["coeffs"], tt), u(tt))[0], sol["cond"]


def test_ode_trig_exact():
    x = uniform(10, -1.0, 1.0)
    B = MinimalSplineBasis(x, Trig(3.0))
    err, cond = _ode_err(B, lambda t: (1.0, 0.0, 1.0), lambda t: -8.0 * torch.sin(3 * t),
                         lambda t: torch.sin(3 * t), -1.0, 1.0, x)
    print(f"ODE T(3) n=10: err={err:.2e} cond={cond:.2e}")
    assert err <= 1e-10


def test_ode_hyp_exact():
    x = uniform(10, -1.0, 1.0)
    B = MinimalSplineBasis(x, Hyp(2.0, 2.0))
    err, cond = _ode_err(B, lambda t: (-4.0, 0.0, 1.0), lambda t: torch.zeros_like(t),
                         lambda t: torch.sinh(2 * t), -1.0, 1.0, x)
    print(f"ODE H(2,2) n=10: err={err:.2e} cond={cond:.2e}")
    assert err <= 1e-10


def test_ode_poly_order():
    errs = []
    for n in (10, 20, 40):
        x = uniform(n, -1.0, 1.0)
        B = MinimalSplineBasis(x, Poly())
        errs.append(_ode_err(B, lambda t: (1.0, 0.0, 1.0),
                             lambda t: -8.0 * torch.sin(3 * t),
                             lambda t: torch.sin(3 * t), -1.0, 1.0, x,
                             with_nodes=False)[0])
    slopes = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
    print(f"ODE B: errs={['%.2e' % e for e in errs]} slopes={['%.2f' % s for s in slopes]}")
    assert all(1.7 <= s <= 4.5 for s in slopes)


def test_boundary_layer_te_reflected():
    eps, n = 1e-2, 16
    x = uniform(n, 0.0, 1.0)
    B = Reflected(MinimalSplineBasis(x, TExp(1.0 / eps)), 0.0, 1.0)
    E = math.exp(-1.0 / eps)

    def u(t):
        return t - (torch.exp(-(1.0 - t) / eps) - E) / (1.0 - E)

    err, cond = _ode_err(B, lambda t: (0.0, 1.0, -eps), lambda t: torch.ones_like(t),
                         u, 0.0, 1.0, x, theta=0.4)
    print(f"ODE layer TE(100) reflected n=16 theta=0.4: err={err:.2e} cond={cond:.2e}")
    assert err <= 1e-9
