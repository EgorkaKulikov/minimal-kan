"""The vectorized Chebyshev formula has removable singularities at +/-1."""
import pytest
import torch

from minimal_kan.baselines import ChebyshevBasis, cheb_vec_layer


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("degree", [0, 1, 4, 8])
def test_trig_chebyshev_matches_polynomial_gradients_at_endpoints(dtype, degree):
    ends = torch.tensor([-1., 1.], dtype=dtype)
    near = torch.nextafter(ends, torch.zeros_like(ends))
    x = torch.cat([torch.tensor([-1.2, -1., -.73, .12, .81, 1., 1.2], dtype=dtype), near]).requires_grad_()
    reference = ChebyshevBasis(degree, input_map="identity", dtype=dtype)
    basis = ChebyshevBasis(degree, method="trig", input_map="identity", dtype=dtype)
    # Match the documented clamp of the trig implementation in the oracle.
    z = x.detach().clamp(-1, 1)
    mask = x.detach().abs() <= 1
    values = basis(x)
    tol = 2e-4 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(values, reference(z), atol=tol, rtol=tol)
    # Preserve the old forward expression exactly, including at the endpoints.
    assert torch.equal(values.detach(), torch.cos(basis.k * torch.acos(z)[..., None]))
    for k in range(degree + 1):
        first, = torch.autograd.grad(values[:, k].sum(), x, retain_graph=True)
        torch.testing.assert_close(first, reference(z, 1)[:, k]*mask, atol=tol, rtol=tol)
        grad, = torch.autograd.grad(values[:, k].sum(), x, create_graph=True, retain_graph=True)
        second, = torch.autograd.grad(grad.sum(), x, retain_graph=True)
        torch.testing.assert_close(grad, reference(z, 1)[:, k]*mask, atol=tol, rtol=tol)
        torch.testing.assert_close(second, reference(z, 2)[:, k]*mask, atol=tol, rtol=tol)


def test_vectorized_chebyshev_backpropagates_through_saturated_tanh():
    dtype = torch.float64
    layer = cheb_vec_layer(2, 1, 4, dtype=dtype)
    x = torch.tensor([[-100., .2], [100., -.4]], dtype=dtype, requires_grad=True)
    layer(x).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[:, 0]) == 0
    assert torch.isfinite(layer.coef.grad).all()


def test_trig_chebyshev_supports_func_transforms_at_endpoints():
    x = torch.tensor([-1e200, -1.2, -1., -.3, .4, 1., 1.2, 1e200], dtype=torch.float64)
    basis = ChebyshevBasis(4, method="trig", input_map="identity")
    ref = ChebyshevBasis(4, input_map="identity")
    expected = ref(x.clamp(-1, 1), 1) * (x.abs() <= 1)[:, None]
    torch.testing.assert_close(torch.func.jvp(basis, (x,), (torch.ones_like(x),))[1], expected)
    torch.testing.assert_close(torch.vmap(torch.func.jacrev(basis))(x), expected)
    torch.testing.assert_close(torch.vmap(torch.func.jacfwd(basis))(x), expected)
