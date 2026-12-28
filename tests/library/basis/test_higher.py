import pytest
import torch

from minimal_kan.basis import GeneratingFunction, MinimalSplineBasis, Poly, to_dense, wronskian_values
from minimal_kan.fit import make_qi, refine
from minimal_kan.nn import EdgeSpec, KANLayer, KANLinear


class GlobalPolynomial(Poly):
    """Use the general determinant path with known polynomial answers."""


@pytest.mark.parametrize("m", [1, 3, 4, 5])
def test_local_basis(m):
    x = torch.tensor([-1., -.81, -.5, -.11, .13, .39, .6, .82, 1.], dtype=torch.float64)
    b = MinimalSplineBasis(x, Poly(), order=m)
    t = x[:-1] + x.diff() * .37
    idx, v = b.sparse(t)
    assert v.shape == (b.n, m + 1) and (v > 0).all()
    assert b.n_basis == b.n + m
    torch.testing.assert_close(to_dense(idx, v, b.n_basis), b(t))
    torch.testing.assert_close(v.sum(-1), torch.ones_like(t))
    chain, c = b.chain_columns()
    torch.testing.assert_close((chain * v[..., None]).sum(1), b.gen.phi(t - c))
    other = MinimalSplineBasis(x, GlobalPolynomial(m))
    torch.testing.assert_close(other(t), b(t), atol=1e-9, rtol=1e-8)
    k = torch.arange(1, b.n)
    a = torch.arange(b.n_basis, dtype=t.dtype).sin()
    t.requires_grad_()
    f = b(t) @ a
    for d in range(m):
        left = b.scatter(k - 1, b.eval_on(x[1:-1], k - 1, d))
        right = b.scatter(k, b.eval_on(x[1:-1], k, d))
        torch.testing.assert_close(left, right, atol=1e-9, rtol=1e-9)
        f, = torch.autograd.grad(f.sum(), t, create_graph=True)
        torch.testing.assert_close(f, b(t, d + 1) @ a)


@pytest.mark.parametrize("m", [1, 3, 4, 5])
def test_higher_fit(m):
    b = MinimalSplineBasis.uniform(6, -1, 1, Poly(m))
    qi = make_qi("theta", b)
    torch.testing.assert_close(qi.matrix() @ b(qi.points()), torch.eye(b.n_basis, dtype=b.x.dtype))
    a = qi.apply(qi.points()**m)
    coef, new = refine(b, a, 12, return_basis=True)
    t = torch.linspace(-1, 1, 93, dtype=b.x.dtype)
    torch.testing.assert_close(new(t) @ coef, t**m)
    layer = KANLinear(1, 1, spline_order=m)
    assert layer.layer.edge_basis(0, 0).order == m


def test_mixed_orders():
    layer = KANLayer(2, 1, [EdgeSpec(Poly(3)), EdgeSpec(Poly(5), param="nodal")])
    z = torch.tensor([[.15, -.41], [.7, .31]], dtype=torch.float64, requires_grad=True)
    y = layer(z)
    torch.testing.assert_close(y[:, 0], sum(layer.edge_function(0, i, z[:, i]) for i in range(2)))
    y.sum().backward()
    torch.testing.assert_close(z.grad.sum(-1), layer.derivative(z)[:, 0])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


class CubicExponential(GeneratingFunction):
    order = 3

    def phi(self, t, deriv=0):
        z, o = torch.zeros_like(t), torch.ones_like(t)
        polynomial = [(o, t, t**2), (z, o, 2 * t), (z, z, 2 * o), (z, z, z)]
        return torch.stack((*polynomial[deriv], t.exp()), -1)


def test_exponential_space():
    b = MinimalSplineBasis.uniform(5, -1, 1, CubicExponential())
    t = torch.linspace(-1, 1, 57, dtype=b.x.dtype)
    torch.testing.assert_close(wronskian_values(b.gen, t), 2 * t.exp())
    qi = make_qi("theta", b)
    coef = qi.matrix() @ b.gen.phi(qi.points())
    for d in range(4):
        torch.testing.assert_close(b(t, d) @ coef, b.gen.phi(t, d), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("kind", ["nodes", "interp", "schoenberg", "theta"])
def test_short_grid(kind):
    b = MinimalSplineBasis.uniform(2, -1, 1, Poly(5))
    qi = make_qi(kind, b)
    torch.testing.assert_close(qi.matrix(), qi.differentiable_matrix())
    assert torch.all(qi.points().diff() > 0)
