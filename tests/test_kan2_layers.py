"""Tests of kan2.layers."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kan2.basis import MinimalSplineBasis  # noqa: E402
from kan2.generating import Poly, Trig  # noqa: E402
from kan2.layers import KAN2, EdgeSpec, KANLayer2  # noqa: E402

DT = torch.float64
GB, GT = Poly(), Trig(2.0)
G_IN = [lambda t: 0.5 - t + 0.7 * t * t,                       # in V_phi for B
        lambda t: torch.sin(2 * t) - 0.3 * torch.cos(2 * t) + 0.2]  # in V_phi for T(2)


def specs(param="coef", qi="theta"):
    return [EdgeSpec(GB, n=8, param=param, qi_kind=qi),
            EdgeSpec(GT, n=10, param=param, qi_kind=qi)]


def zpts(m=64, seed=0, lo=-1.0, hi=1.0, extra=True):
    g = torch.Generator().manual_seed(seed)
    z = lo + (hi - lo) * torch.rand(m, 2, generator=g, dtype=DT)
    if extra:
        z = torch.cat([z, torch.tensor([[-1.0, 1.0], [1.0, -1.0], [1.3, -1.7]], dtype=DT)])
    return z


def mixed():
    s = specs("coef") + specs("nodal", "theta") + specs("nodal", "interp")
    return [[s[0], s[3]], [s[2], s[5]], [s[4], s[1]]]


EDGES = {"coef": lambda: specs("coef"), "nodal-theta": lambda: specs("nodal"),
         "nodal-interp": lambda: specs("nodal", "interp"), "mixed": mixed}


@pytest.mark.parametrize("res", [False, True])
@pytest.mark.parametrize("kind", list(EDGES))
def test_forward_manual_sum(kind, res):
    L = KANLayer2(2, 3, EDGES[kind](), residual=res)
    L.reset_parameters(torch.Generator().manual_seed(1), 1.0)
    z = zpts()
    C = L.coefficients()
    ref = torch.zeros(z.shape[0], 3, dtype=DT)
    for q in range(3):
        for p in range(2):
            s = L.grid[q][p]
            Om = MinimalSplineBasis(s.nodes, s.generating).eval(z[:, p])
            ref[:, q] += Om @ C[q, p, :Om.shape[1]]
            if res:
                ref[:, q] += L.w[q, p] * torch.nn.functional.silu(z[:, p])
    torch.testing.assert_close(L(z).detach(), ref.detach(), rtol=0, atol=1e-14)


def test_bases_shared_per_input():
    L = KANLayer2(2, 3, mixed())
    assert len(L.bases) == 2 and len(L._meta) == 6


def test_nodal_theta_init_reproduces_V_phi():
    fn = [G_IN for _ in range(3)]
    Ln, Lc = KANLayer2(2, 3, specs("nodal")), KANLayer2(2, 3, specs("coef"))
    Ln.init_from_function(fn)
    Lc.init_from_function(fn)
    t = torch.linspace(-1, 1, 1001, dtype=DT)
    for q in range(3):
        for p in range(2):
            err = (Ln.edge_function(q, p, t).detach() - G_IN[p](t)).abs().max()
            assert err < 1e-11, (q, p, float(err))
    torch.testing.assert_close(Ln.coefficients().detach(), Lc.coefficients().detach(),
                               rtol=0, atol=1e-14)


def test_nodal_interp_is_interpolatory():
    L = KANLayer2(2, 3, specs("nodal", "interp"))
    L.reset_parameters(torch.Generator().manual_seed(2), 1.0)
    V = L.nodal_values()
    for q in range(3):
        for p in range(2):
            tau = L.nodal_points(q, p)
            f = L.edge_function(q, p, tau).detach()
            torch.testing.assert_close(f, V[q, p, :tau.numel()].detach(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("qi", ["theta", "interp"])
def test_grad_nodal_is_lambdaT_grad_coef(qi):
    Ln, Lc = KANLayer2(2, 3, specs("nodal", qi)), KANLayer2(2, 3, specs("coef"))
    Ln.reset_parameters(torch.Generator().manual_seed(3), 1.0)
    with torch.no_grad():
        for g in range(len(Ln._meta)):
            Lc.params[g].copy_(Ln._coef(g))
    z = zpts(extra=False)
    W = torch.randn(z.shape[0], 3, generator=torch.Generator().manual_seed(4), dtype=DT)
    (Ln(z) * W).sum().backward()
    (Lc(z) * W).sum().backward()
    for g in range(len(Ln._meta)):
        lam = getattr(Ln, f"_lam{g}")
        torch.testing.assert_close(Ln.params[g].grad, Lc.params[g].grad @ lam,
                                   rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", list(EDGES))
def test_input_derivative(kind):
    L = KANLayer2(2, 3, EDGES[kind](), residual=True)
    L.reset_parameters(torch.Generator().manual_seed(5), 1.0)
    z = zpts(lo=-0.97, hi=0.97, extra=False).requires_grad_(True)
    y = L(z)
    for q in range(3):
        gz = torch.autograd.grad(y[:, q].sum(), z, retain_graph=True)[0]
        for p in range(2):
            d = L.edge_function(q, p, z[:, p].detach(), deriv=1).detach()
            torch.testing.assert_close(gz[:, p], d, rtol=0, atol=1e-12)


@pytest.mark.parametrize("param,qi,width", [("coef", "theta", lambda n: n + 2),
                                            ("nodal", "theta", lambda n: 2 * n + 1),
                                            ("nodal", "interp", lambda n: n + 2)])
def test_n_trainable(param, qi, width):
    n = 7
    L = KANLayer2(3, 4, EdgeSpec(GT, n=n, param=param, qi_kind=qi))
    assert L.n_trainable() == 4 * 3 * width(n)
    assert len(L.bases) == 1 and len(L._meta) == 1


def test_kan2_stack():
    e = [specs("coef"), EdgeSpec(GT, n=6, param="nodal"), EdgeSpec(GB, n=5, param="nodal",
                                                                   qi_kind="interp")]
    net = KAN2([2, 3, 2, 1], e, residual=[False, True, False])
    z = zpts()
    out = z
    for layer in net.layers:
        out = layer(out)
    torch.testing.assert_close(net(z), out, rtol=0, atol=0)
    assert net.n_trainable() == 3 * (10 + 12) + 2 * 3 * 13 + 2 * 3 + 1 * 2 * 7
    assert net(z).shape == (z.shape[0], 1)
